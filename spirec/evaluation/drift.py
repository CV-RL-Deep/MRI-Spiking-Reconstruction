"""
Rollouts and statistics of the stateful experiment.

Drift is the SSIM with real context minus the SSIM in the rollout, slice by slice:
what is lost only because the model reads its own output.
"""

from typing import Dict, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from skimage.metrics import structural_similarity

from spirec.configs.config import Config
from spirec.core.geometry import GeometryOps
from spirec.data.cache import VolumeLoader
from spirec.data.slice_store import SliceStore
from spirec.evaluation.metrics import (
    calc_focal_frequency_error,
    calc_gradient_sharpness_error,
)
from spirec.inference.sequence import SlicePredictor

FLOOR = "repeat_last"
SHORT_HORIZON = 10


# --------------------------------------------------------------------------
# Rollouts
# --------------------------------------------------------------------------


def rollout_start(depth: int, config: Config) -> int:
    """First generated slice: the rollout is centred in the volume."""
    return depth // 2 - config.seq.rollout_steps // 2


def testable(store: SliceStore, names: Sequence[str], config: Config):
    """Volumes deep enough for the build-up and the rollout."""
    before = config.seq.warmup + config.seq.max_context
    keep = []
    for name in names:
        depth = store.volumes.get(name, {"depth": 0})["depth"]
        start = rollout_start(depth, config)
        if start >= before and start + config.seq.rollout_steps <= depth:
            keep.append(name)
    return keep


def slice_metrics(truth: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Metrics of one slice at native resolution, values in [0, 1]."""
    brain = truth > 0.01
    ssim, ssim_map = structural_similarity(
        truth, pred, data_range=1.0, full=True
    )
    err = np.abs(truth - pred)
    mse = float(np.mean(err**2))
    return {
        "SSIM": float(ssim),
        "SSIM_brain": float(ssim_map[brain].mean()) if brain.any() else np.nan,
        "MAE": float(err.mean()),
        "MAE_brain": float(err[brain].mean()) if brain.any() else np.nan,
        "PSNR": -10 * np.log10(max(mse, 1e-10)),
        "Grad_Error": calc_gradient_sharpness_error(truth, pred),
        "FFL": calc_focal_frequency_error(truth, pred),
        # Above 0: the brain is too bright (white-out). Below 0: too dark
        "Brightness_error": float((pred - truth)[brain].mean())
        if brain.any()
        else np.nan,
    }


class DriftEvaluator:
    """Rolls out one model on the test volumes, with real and with own context."""

    def __init__(
        self,
        config: Config,
        store: SliceStore,
        paths: Dict[str, str],
        device: torch.device,
        batch_size: int = 8,
    ):
        """paths: file of every test volume, by its name in the store."""
        self.cfg = config
        self.store = store
        self.device = device
        self.batch_size = batch_size
        self.names = testable(store, list(paths), config)
        self.truth = {}
        for name in self.names:
            volume = VolumeLoader.load(paths[name]).t1
            start = rollout_start(len(volume), config)
            # From one slice earlier: the floor repeats that one
            self.truth[name] = volume[
                start - 1 : start + config.seq.rollout_steps
            ].copy()

    @torch.no_grad()
    def predict(
        self,
        predictor: SlicePredictor,
        own_context: bool,
        wipe: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
        """
        Returns the native-resolution rollout of each volume, (steps, H, W), and
        the activity of every neuron layer at each step.
        """
        seq = self.cfg.seq
        predictor.model.eval()
        run = seq.max_context + seq.warmup + seq.rollout_steps
        amp = self.cfg.train.use_amp and self.device.type == "cuda"
        volumes, activity = {}, _ActivityLog(predictor.model, seq.warmup)

        with activity:
            for i in range(0, len(self.names), self.batch_size):
                names = self.names[i : i + self.batch_size]
                stacks, inside = [], []
                for name in names:
                    depth = self.store.volumes[name]["depth"]
                    first = (
                        rollout_start(depth, self.cfg)
                        - seq.warmup
                        - seq.max_context
                    )
                    stacks.append(self.store.read(name, first, run))
                    inside.append(self.store.inside(name))
                slices = torch.from_numpy(np.stack(stacks)).to(self.device)
                mask = torch.from_numpy(np.stack(inside))[:, None]

                def on_step(step):
                    activity.add_events(predictor.encoder.density)
                    activity.next_step(step)

                activity.weight, activity.step = len(names), 0
                with torch.autocast(self.device.type, enabled=amp):
                    preds = predictor.run(
                        slices.float(),
                        mask.to(self.device),
                        # The first generated slice still has real context only
                        own_from=seq.warmup + 1 if own_context else None,
                        wipe_from=seq.warmup if wipe else None,
                        on_step=on_step,
                    )
                for name, pred in zip(names, preds[:, seq.warmup :]):
                    volumes[name] = self._to_native(name, pred)
        return volumes, activity.table()

    def _to_native(self, name: str, pred: torch.Tensor) -> np.ndarray:
        h, w = self.truth[name].shape[1:]
        top, left, _, _ = self.store.volumes[name]["box"]
        native = GeometryOps.inverse_resize_pad(
            pred.clamp(0, 1)[:, None],
            (h, w),
            min(self.store.size[0] / h, self.store.size[1] / w),
            torch.tensor([top, left]),
        )
        return native[:, 0].clamp(0, 1).cpu().numpy()

    def score(self, volumes: Dict[str, np.ndarray]) -> pd.DataFrame:
        """One row per volume and step."""
        rows = []
        for name, volume in volumes.items():
            for k, pred in enumerate(volume, start=1):
                metrics = slice_metrics(self.truth[name][k], pred)
                rows.append({"volume": name, "k": k, **metrics})
        return pd.DataFrame(rows)

    def score_floor(self) -> pd.DataFrame:
        """Repeats the last real slice: before the rollout, or before each slice."""
        steps = self.cfg.seq.rollout_steps
        frames = []
        for context in ("real", "rollout"):
            volumes = {
                n: (t[:-1] if context == "real" else np.repeat(t[:1], steps, 0))
                for n, t in self.truth.items()
            }
            frames.append(self.score(volumes).assign(context=context))
        return pd.concat(frames, ignore_index=True)


class _ActivityLog:
    """Mean output and membrane potential of each neuron layer, per step."""

    def __init__(self, model: torch.nn.Module, skip: int):
        self.layers = {
            name: m for name, m in model.named_modules() if hasattr(m, "w_beta")
        }
        self.skip = skip  # Build-up steps, numbered 0, -1, ... in the table
        self.weight = 1
        self.step = 0
        self.sums: Dict[Tuple[str, int], np.ndarray] = {}

    def __enter__(self):
        self.handles = [
            layer.register_forward_hook(self._hook(name))
            for name, layer in self.layers.items()
        ]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()

    def _hook(self, name: str):
        def record(module, _, output):
            spikes, membrane = output
            trace = None
            if isinstance(membrane, tuple):  # ALIF
                membrane, trace = membrane
            per_channel = spikes.float().mean(dim=(0, 1, 3, 4))
            values = torch.stack(
                [
                    per_channel.mean(),
                    (per_channel < 1e-3).float().mean(),  # Silent channels
                    membrane.float().abs().mean(),
                    # Mean rise of the threshold by adaptation
                    (F.softplus(module.w_gamma) * trace).float().mean()
                    if trace is not None
                    else membrane.new_zeros(()).float(),
                ]
            )
            key = (name, self.step)
            self.sums[key] = self.sums.get(key, 0) + self.weight * np.append(
                values.cpu().numpy(), 1.0
            )

        return record

    def add_events(self, density) -> None:
        """Share of tissue pixels with an event in the newest input map."""
        if density is not None:
            key = ("input_events", self.step)
            self.sums[key] = self.sums.get(key, 0) + self.weight * np.array(
                [float(density), 0.0, 0.0, 0.0, 1.0]
            )

    def next_step(self, step: int) -> None:
        self.step = step + 1

    def table(self) -> pd.DataFrame:
        rows = []
        for (layer, step), total in self.sums.items():
            activity, silent, membrane, rise = total[:4] / total[4]
            rows.append(
                {
                    "layer": layer,
                    "k": step - self.skip + 1,
                    "activity": activity,
                    "silent_channels": silent,
                    "membrane_abs": membrane,
                    "threshold_rise": rise,
                }
            )
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

# Every contrast is a weighted sum of models. Negative drift contrasts are good.
CONTRASTS = {
    "Spikes, with memory (SNN-carry - Twin-carry)": {
        "snn_carry": 1,
        "twin_carry": -1,
    },
    "Memory, in the SNN (SNN-carry - SNN-reset)": {
        "snn_carry": 1,
        "snn_reset": -1,
    },
    "Memory, in the twin (Twin-carry - Twin-reset)": {
        "twin_carry": 1,
        "twin_reset": -1,
    },
    "Spikes, without memory (SNN-reset - Twin-reset)": {
        "snn_reset": 1,
        "twin_reset": -1,
    },
    "Extra memory gain from spikes (interaction)": {
        "snn_carry": 1,
        "snn_reset": -1,
        "twin_carry": -1,
        "twin_reset": 1,
    },
    "SNN-carry - vanilla U-Net": {"snn_carry": 1, "vanilla_unet": -1},
}
SPIKES_CARRY, MEMORY_SNN, MEMORY_TWIN, SPIKES_RESET = list(CONTRASTS)[:4]
SNN_VANILLA = "SNN-carry - vanilla U-Net"


def volume_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    One value per run, test volume, horizon and measure.

    metrics has the columns model, n_ctx, seed, stage, checkpoint, context
    (real, rollout, wiped), volume, k and the slice metrics.
    """
    keys = ["n_ctx", "model", "seed", "stage", "checkpoint", "volume"]
    frames = []
    last = int(metrics["k"].max())
    for horizon in sorted({min(SHORT_HORIZON, last), last}):
        part = metrics[metrics["k"] <= horizon]
        wide = part.pivot_table(
            index=keys, columns="context", values=["SSIM", "MAE"]
        )
        measures = {
            "drift": wide["SSIM"]["real"] - wide["SSIM"]["rollout"],
            "rollout_ssim": wide["SSIM"]["rollout"],
            "real_ssim": wide["SSIM"]["real"],
            "real_mae": wide["MAE"]["real"],
            "mae_growth": wide["MAE"]["rollout"] - wide["MAE"]["real"],
        }
        if "wiped" in wide["SSIM"]:
            measures["wiped_loss"] = (
                wide["SSIM"]["rollout"] - wide["SSIM"]["wiped"]
            )
        for measure, values in measures.items():
            frames.append(
                values.dropna()
                .rename("value")
                .reset_index()
                .assign(horizon=horizon, measure=measure)
            )
    return pd.concat(frames, ignore_index=True)


def contrast_table(
    table: pd.DataFrame,
    n_boot: int = 10000,
    seed: int = 0,
    contrasts: Dict[str, Dict[str, int]] = CONTRASTS,
) -> pd.DataFrame:
    """
    Paired differences between models, for seeds that all of them have.

    ci_low/ci_high: 95% bootstrap interval over test volumes, seeds averaged.
    ci2_low/ci2_high: the same, with the seeds resampled too. With 3 seeds that
    interval is rough, but it shows how much depends on the training run.
    """
    rng = np.random.default_rng(seed)
    rows = []
    groups = ["n_ctx", "stage", "checkpoint", "horizon", "measure"]
    for key, part in table.groupby(groups):
        cube = part.pivot(
            index="volume", columns=["model", "seed"], values="value"
        )
        for name, weights in contrasts.items():
            if not set(weights) <= set(part["model"]):
                continue
            seeds = sorted(
                set.intersection(*(set(cube[m].columns) for m in weights))
            )
            if not seeds:
                continue
            diff = sum(w * cube[m][seeds] for m, w in weights.items()).dropna()
            values = diff.to_numpy()  # (volumes, seeds)
            v, s = values.shape
            pick_v = rng.integers(v, size=(n_boot, v))
            by_volume = values.mean(1)[pick_v].mean(1)
            pick_s = rng.integers(s, size=(n_boot, s))
            both = np.stack(
                [values[pick_v, pick_s[:, [j]]].mean(1) for j in range(s)]
            ).mean(0)
            low, high = np.quantile(by_volume, [0.025, 0.975])
            low2, high2 = np.quantile(both, [0.025, 0.975])
            per_seed = values.mean(0)
            rows.append(
                {
                    **dict(zip(groups, key)),
                    "contrast": name,
                    "effect": values.mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "ci2_low": low2,
                    "ci2_high": high2,
                    "per_seed": " ".join(f"{x:+.4f}" for x in per_seed),
                    "n_seeds": s,
                    "n_volumes": v,
                    "reliable": bool(
                        (np.all(per_seed > 0) or np.all(per_seed < 0))
                        and (low > 0 or high < 0)
                    ),
                }
            )
    return pd.DataFrame(rows)


def primary_horizon(
    metrics: pd.DataFrame,
    floor: pd.DataFrame,
    n_ctx: int,
    checkpoint: str = "best",
) -> int:
    """
    The full rollout, unless both carry models end below "repeat the last real
    slice" after stage 1. Late steps then say little about drift.
    """
    last = int(metrics["k"].max())
    end = metrics[
        (metrics["k"] == last)
        & (metrics["context"] == "rollout")
        & (metrics["stage"] == "real")
        & (metrics["checkpoint"] == checkpoint)
        & (metrics["n_ctx"] == n_ctx)
    ]
    limit = floor[(floor["k"] == last) & (floor["context"] == "rollout")]
    means = end.groupby("model")["SSIM"].mean()
    carry = [m for m in ("snn_carry", "twin_carry") if m in means]
    if carry and all(means[m] < limit["SSIM"].mean() for m in carry):
        return min(SHORT_HORIZON, last)
    return last


def verdict(
    contrasts: pd.DataFrame,
    n_ctx: int,
    horizon: int,
    stage: str = "real",
    checkpoint: str = "best",
) -> str:
    """Applies the decision rule. A difference counts only if it is reliable."""
    part = contrasts[
        (contrasts["n_ctx"] == n_ctx)
        & (contrasts["horizon"] == horizon)
        & (contrasts["stage"] == stage)
        & (contrasts["checkpoint"] == checkpoint)
    ].set_index(["measure", "contrast"])
    needed = [SPIKES_CARRY, MEMORY_SNN, MEMORY_TWIN, SPIKES_RESET]
    if any(("drift", c) not in part.index for c in needed):
        return "Not decided: some of the four models are missing"

    def better(contrast: str) -> bool:
        row = part.loc[("drift", contrast)]
        return bool(row["reliable"] and row["effect"] < 0)

    quality = part.loc[("rollout_ssim", SPIKES_CARRY)]
    quality_snn = part.loc[("rollout_ssim", MEMORY_SNN)]
    worse = any(
        bool(q["reliable"] and q["effect"] < 0) for q in (quality, quality_snn)
    )
    main = part.loc[("drift", SPIKES_CARRY)]
    if better(SPIKES_CARRY) and better(MEMORY_SNN):
        if worse:
            return "Inconclusive: SNN-carry drifts less, but its rollouts are worse"
        text = "Hypothesis supported: SNN-carry drifts less than both controls"
        if ("drift", SNN_VANILLA) in part.index:
            dense = part.loc[("drift", SNN_VANILLA)]
            if dense["reliable"] and dense["effect"] > 0:
                text += ", but more than the vanilla U-Net"
        return text
    if main["reliable"] and main["effect"] > 0:
        return "Hypothesis rejected: SNN-carry drifts more than Twin-carry"
    if better(SPIKES_CARRY) and better(SPIKES_RESET):
        return "Spikes reduce drift, carried memory is not needed"
    if better(MEMORY_SNN) and better(MEMORY_TWIN):
        return "Memory reduces drift, spikes are not needed"
    if better(SPIKES_CARRY):
        return (
            "Hypothesis not supported: SNN-carry drifts less than Twin-carry, "
            "but not less than SNN-reset"
        )
    gain = max(0.0, -main["ci_low"])
    return (
        "No reliable difference between SNN-carry and Twin-carry. An SNN "
        f"advantage above {gain:.3f} SSIM is unlikely with these data"
    )


def pilot_report(contrasts: pd.DataFrame) -> str:
    """Answers the two questions of the pilot (one seed, stage 1 only)."""
    horizon = contrasts["horizon"].max()
    part = contrasts[
        (contrasts["horizon"] == horizon)
        & (contrasts["stage"] == "real")
        & (contrasts["checkpoint"] == "best")
    ].set_index(["n_ctx", "measure", "contrast"])

    def line(n_ctx: int, measure: str, contrast: str):
        row = part.loc[(n_ctx, measure, contrast)]
        text = (
            f"  {contrast}, {measure}: {row['effect']:+.4f} "
            f"[{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]"
        )
        return bool(row["reliable"] and row["effect"] < 0), text

    works = [line(1, "real_mae", c) for c in (MEMORY_SNN, MEMORY_TWIN)]
    helps = [
        line(3, measure, c)
        for measure in ("real_mae", "drift")
        for c in (MEMORY_SNN, MEMORY_TWIN)
    ]
    out = ["1. Does carried state work? (1 context slice, lower is better)"]
    out += [text for _, text in works]
    if all(good for good, _ in works):
        out.append("  -> Yes. Go on with the full experiment.")
    else:
        out.append("  -> Not in both models. Stop here and check first.")
    out.append("2. Does it still add something with 3 context slices?")
    out += [text for _, text in helps]
    if any(good for good, _ in helps):
        out.append("  -> Yes. Use CONTEXT = 3 for the full experiment.")
    else:
        out.append("  -> No. Use CONTEXT = 1 for the full experiment.")
    return "\n".join(out)
