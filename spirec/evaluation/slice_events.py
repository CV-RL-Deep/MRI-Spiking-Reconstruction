"""The slice-events experiment: event threshold, pilot report and pilot figure."""

import json
import os

from typing import Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from skimage.metrics import structural_similarity

from spirec.configs.config import Config
from spirec.data.slice_store import SliceStore
from spirec.evaluation.drift import SHORT_HORIZON, rollout_start, testable
from spirec.evaluation.stateful_figures import FLOOR_STYLE, RC, _save
from spirec.inference.encoding import encode_step
from spirec.training.runner import _write_atomic

THRESHOLDS = tuple(round(0.02 + 0.005 * i, 3) for i in range(17))  # to 0.1
TARGET_SSIM = 0.90
TRAIN_VOLUMES = 40
GATE = 0.05  # Loss of rollout SSIM from which the full run needs a discussion

INPUT_LABELS = {
    "slices": ("Slices", "#444444"),
    "changes": ("Changes", "#257de0"),
    "events": ("Events", "#f47230"),
    "only": ("Events only", "#1a9c6b"),
}


# -- Threshold ---------------------------------------------------------------


def threshold_table(
    store: SliceStore, names: Sequence[str], config: Config
) -> pd.DataFrame:
    """
    How well perfect events rebuild the last slice of a rollout, and how many
    tissue pixels send an event per slice.
    """
    steps = config.seq.rollout_steps
    rows = []
    for name in names:
        top, left, h, w = store.volumes[name]["box"]
        start = rollout_start(store.volumes[name]["depth"], config)
        slices = torch.from_numpy(
            store.read(name, start - 1, steps + 1).astype(np.float32)
        )[:, top : top + h, left : left + w]
        for threshold in THRESHOLDS:
            reference, density = slices[0], []
            for new in slices[1:]:
                count, reference = encode_step(reference, new, threshold)
                tissue = new > 0.01
                density.append(float((count != 0)[tissue].float().mean()))
            rows.append(
                {
                    "volume": name,
                    "threshold": threshold,
                    "ssim_last": structural_similarity(
                        slices[-1].numpy(), reference.numpy(), data_range=1.0
                    ),
                    "event_density": np.mean(density),
                }
            )
    table = pd.DataFrame(rows).drop(columns="volume")
    return table.groupby("threshold").mean().reset_index()


def choose_threshold(
    root: str, store: SliceStore, split: dict, config: Config
) -> Tuple[float, pd.DataFrame]:
    """
    The largest threshold whose events still rebuild the last slice with an SSIM
    of at least TARGET_SSIM. Uses training volumes only and is kept in root.
    """
    path = os.path.join(root, "threshold.json")
    if not os.path.exists(path):
        names = testable(store, split["train"], config)[:TRAIN_VOLUMES]
        table = threshold_table(store, names, config)
        good = table[table["ssim_last"] >= TARGET_SSIM]
        chosen = float((good if len(good) else table.head(1))["threshold"].max())
        os.makedirs(root, exist_ok=True)
        _write_atomic(
            path,
            json.dumps(
                {"threshold": chosen, "table": table.to_dict("records")}, indent=1
            ),
        )
    with open(path) as stream:
        saved = json.load(stream)
    return saved["threshold"], pd.DataFrame(saved["table"])


# -- Pilot -------------------------------------------------------------------


def split_model(table: pd.DataFrame) -> pd.DataFrame:
    """Adds the columns body, input and output."""
    parts = table["model"].str.split("_", expand=True)
    return table.assign(body=parts[0], input=parts[1], output=parts[2])


def pilot_table(volume_table: pd.DataFrame) -> pd.DataFrame:
    """Means over the first steps, one row per input and output."""
    horizon = min(SHORT_HORIZON, int(volume_table["horizon"].max()))
    part = split_model(volume_table[volume_table["horizon"] == horizon])
    part = part[part["measure"].isin(["rollout_ssim", "drift", "real_ssim"])]
    table = part.pivot_table(
        index=["input", "output"], columns=["measure", "body"], values="value"
    )
    table["score", "mean"] = table["rollout_ssim"].mean(axis=1)
    return table.sort_values(("score", "mean"), ascending=False)


def pilot_report(table: pd.DataFrame) -> str:
    """Applies the plan: best event input by mean rollout SSIM of both bodies."""
    score = table["score", "mean"]
    events = [i for i in score.index if i[0] in ("events", "only")]
    best = score.loc[events].idxmax()
    # Slices with their own best output, so that events get no head start
    ref = score.loc[[i for i in score.index if i[0] == "slices"]].idxmax()
    slices = table.loc[ref, "rollout_ssim"]
    loss = slices - table.loc[best, "rollout_ssim"]
    lines = [
        f"Best event input: {INPUT_LABELS[best[0]][0]}, predicting the "
        f"{'next slice' if best[1] == 'slice' else 'change'} "
        f"(mean rollout SSIM {score[best]:.3f}).",
        f"Rollout SSIM against the better Slices model (output: {ref[1]}): "
        + ", ".join(
            f"{'SNN' if b == 'snn' else 'twin'} {-v:+.3f}"
            for b, v in loss.items()
        )
        + ".",
    ]
    if (loss > GATE).all():
        lines.append(
            f"STOP: both models lose more than {GATE} with events. Discuss this "
            "before the full run."
        )
    else:
        lines.append("The full run can go ahead with this input and output.")
    lines.append("This is one seed on validation volumes, not a result.")
    return "\n".join(lines)


def pilot_figure(metrics: pd.DataFrame, floor: pd.DataFrame, folder: str):
    """Rollout SSIM by step. Columns: body. Colour: input. Dashes: change."""
    part = split_model(metrics[metrics["context"] == "rollout"])
    mean = part.groupby(["body", "input", "output", "k"])["SSIM"].mean()
    base = floor[floor["context"] == "rollout"].groupby("k")["SSIM"].mean()
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
        for ax, body in zip(axes, ("snn", "twin")):
            for name, (label, color) in INPUT_LABELS.items():
                for output, ls in (("slice", "-"), ("change", (0, (4, 2)))):
                    if (body, name, output) not in mean.index.droplevel("k"):
                        continue
                    y = mean[body, name, output]
                    ax.plot(
                        y.index, y, color=color, ls=ls, lw=2,
                        label=f"{label}, predicts {output}",
                    )
            ax.plot(base.index, base, **FLOOR_STYLE)
            ax.set_title("SNN" if body == "snn" else "Non-spiking twin")
            ax.set_xlabel("Rollout step")
        axes[0].set_ylabel("Rollout SSIM (higher is better)")
        fig.tight_layout()
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=4,
        )
        _save(fig, folder, "pilot_rollouts")
    return fig


def event_density(activity: pd.DataFrame) -> pd.DataFrame:
    """Share of tissue pixels with an event, with real and with own context."""
    part = activity[(activity["layer"] == "input_events") & (activity["k"] >= 2)]
    return part.pivot_table(index="model", columns="context", values="activity")
