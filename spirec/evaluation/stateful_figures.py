"""Figures of the stateful experiment, drawn from its saved tables only."""

import glob
import os

from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spirec.evaluation.drift import CONTRASTS

# Colour tells spiking from non-spiking, the line style tells carry from reset.
# The dense references and the floor are grey.
STYLE = {
    "snn_carry": ("SNN-carry", "#257de0", "-"),
    "snn_reset": ("SNN-reset", "#257de0", (0, (4, 2))),
    "twin_carry": ("Twin-carry", "#f47230", "-"),
    "twin_reset": ("Twin-reset", "#f47230", (0, (4, 2))),
    "vanilla_unet": ("Vanilla U-Net", "#444444", "-"),
    "masked_unet": ("Masked U-Net", "#444444", (0, (1, 1.5))),
}
FLOOR_STYLE = dict(color="#aaaaaa", lw=1.5, ls="-", label="Repeat last slice")
STAGE_TITLES = {
    "real": "Stage 1: trained on real context",
    "own": "Stage 2: also trained on own predictions",
}
RC = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#999999",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.titlesize": 10,
    "axes.titlelocation": "left",
    "legend.frameon": False,
}


def _save(fig, folder: str, name: str) -> None:
    os.makedirs(folder, exist_ok=True)
    for kind in ("png", "pdf"):
        fig.savefig(
            os.path.join(folder, f"{name}.{kind}"), dpi=200, bbox_inches="tight"
        )


def _stages(table: pd.DataFrame) -> List[str]:
    return [s for s in STAGE_TITLES if s in set(table["stage"])]


def _legend_below(fig, ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4
    )


def drift_curves(
    metrics: pd.DataFrame,
    floor: pd.DataFrame,
    n_ctx: int,
    folder: str,
    checkpoint: str = "best",
):
    """Rollout SSIM and drift at every step, averaged over volumes and seeds."""
    data = metrics[
        (metrics["n_ctx"] == n_ctx) & (metrics["checkpoint"] == checkpoint)
    ]
    stages = _stages(data)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            2,
            len(stages),
            figsize=(4.8 * len(stages), 6),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for col, stage in enumerate(stages):
            part = data[data["stage"] == stage]
            curves = part.pivot_table(
                index="k", columns=["context", "model"], values="SSIM"
            )
            for model, (label, color, ls) in STYLE.items():
                if ("rollout", model) not in curves:
                    continue
                own = curves["rollout"][model]
                real = curves["real"][model]
                style = dict(color=color, ls=ls, lw=1.8, label=label)
                axes[0, col].plot(own.index, own, **style)
                axes[1, col].plot(own.index, real - own, **style)
            limit = floor[floor["context"] == "rollout"]
            limit = limit.groupby("k")["SSIM"].mean()
            axes[0, col].plot(limit.index, limit, **FLOOR_STYLE)
            axes[0, col].set_title(STAGE_TITLES[stage])
            axes[1, col].set_xlabel("Rollout step")
        axes[0, 0].set_ylabel("Rollout SSIM (higher is better)")
        axes[1, 0].set_ylabel("Drift: SSIM lost to own context")
        fig.tight_layout()
        _legend_below(fig, axes[0, 0])
        _save(fig, folder, f"drift_curves_n{n_ctx}")
    return fig


def effects(
    contrasts: pd.DataFrame,
    n_ctx: int,
    horizon: int,
    folder: str,
    checkpoint: str = "best",
):
    """Difference in drift for each comparison, with intervals and seeds."""
    data = contrasts[
        (contrasts["n_ctx"] == n_ctx)
        & (contrasts["horizon"] == horizon)
        & (contrasts["measure"] == "drift")
        & (contrasts["checkpoint"] == checkpoint)
    ]
    stages = _stages(data)
    names = [c for c in CONTRASTS if c in set(data["contrast"])]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            1,
            len(stages),
            figsize=(3 + 3.4 * len(stages), 0.55 * len(names) + 1.4),
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        for ax, stage in zip(axes[0], stages):
            part = data[data["stage"] == stage].set_index("contrast")
            for y, name in enumerate(names):
                if name not in part.index:
                    continue
                row = part.loc[name]
                ax.plot(
                    [row["ci2_low"], row["ci2_high"]], [y, y], "#c9c9c9", lw=5
                )
                ax.plot(
                    [row["ci_low"], row["ci_high"]], [y, y], "#444444", lw=1.8
                )
                seeds = [float(v) for v in row["per_seed"].split()]
                ax.plot(
                    seeds, [y + 0.27] * len(seeds), "|", color="#444444", ms=6
                )
                ax.plot(
                    row["effect"],
                    y,
                    "o",
                    ms=7,
                    mec="#191919",
                    mfc="#191919" if row["reliable"] else "white",
                )
            ax.axvline(0, color="#999999", lw=1)
            ax.set_title(STAGE_TITLES[stage])
            ax.set_xlabel("Difference in drift (left of 0: drifts less)")
        axes[0, 0].set_yticks(range(len(names)), names)
        axes[0, 0].invert_yaxis()
        fig.text(
            0.5,
            -0.06,
            f"Steps 1-{horizon}. Dark line: 95% interval over volumes. Grey: also "
            "over seeds. Ticks: single seeds. Filled dot: reliable.",
            ha="center",
            color="#666666",
            fontsize=8,
        )
        fig.tight_layout()
        _save(fig, folder, f"effects_n{n_ctx}")
    return fig


def training_curves(history: pd.DataFrame, n_ctx: int, folder: str):
    """Validation loss per epoch. The loss is the same for all models."""
    data = history[history["n_ctx"] == n_ctx]
    stages = _stages(data)
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            1, len(stages), figsize=(4.8 * len(stages), 3.4), squeeze=False
        )
        for ax, stage in zip(axes[0], stages):
            part = data[data["stage"] == stage]
            curves = part.pivot_table(
                index="epoch", columns="model", values="val_loss"
            )
            for model, (label, color, ls) in STYLE.items():
                if model in curves:
                    ax.plot(
                        curves.index,
                        curves[model],
                        color=color,
                        ls=ls,
                        lw=1.8,
                        label=label,
                    )
            ax.set_yscale("log")
            ax.set_title(STAGE_TITLES[stage])
            ax.set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Validation loss (log scale)")
        fig.tight_layout()
        _legend_below(fig, axes[0, 0])
        _save(fig, folder, f"training_curves_n{n_ctx}")
    return fig


def layer_activity(
    activity: pd.DataFrame, n_ctx: int, folder: str, checkpoint: str = "best"
):
    """Mean output of each neuron layer over the stage 1 rollout."""
    data = activity[
        (activity["n_ctx"] == n_ctx)
        & (activity["checkpoint"] == checkpoint)
        & (activity["stage"] == "real")
        & (activity["context"] == "rollout")
    ]
    models = [m for m in STYLE if m in set(data["model"])]
    layers = list(dict.fromkeys(data["layer"]))
    top = data.groupby(["model", "layer", "k"])["activity"].mean().max()
    with plt.rc_context({**RC, "axes.grid": False}):
        fig, axes = plt.subplots(
            1,
            len(models),
            figsize=(2.9 * len(models) + 1, 3.2),
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        for ax, model in zip(axes[0], models):
            grid = data[data["model"] == model].pivot_table(
                index="layer", columns="k", values="activity"
            )
            image = ax.imshow(
                grid.loc[layers],
                aspect="auto",
                cmap="Blues",
                vmin=0,
                vmax=top,
                extent=(grid.columns[0], grid.columns[-1], len(layers), 0),
            )
            ax.axvline(1, color="#191919", lw=1)
            ax.set_title(STYLE[model][0])
            ax.set_xlabel("Rollout step (line: start)")
        axes[0, 0].set_yticks(
            np.arange(len(layers)) + 0.5,
            [name.replace(".plif", "") for name in layers],
        )
        fig.colorbar(image, ax=axes, label="Mean output (SNN: firing rate)")
        _save(fig, folder, f"layer_activity_n{n_ctx}")
    return fig


def examples(
    results: str, n_ctx: int, stage: str, folder: str, volume: int = 0
):
    """Rollouts of one test volume next to the true slices."""
    truth_file = np.load(os.path.join(results, "example_truth.npz"))
    name = truth_file.files[volume]
    truth = truth_file[name]
    rows: Dict[str, np.ndarray] = {"True slice": truth}
    for model, (label, _, _) in STYLE.items():
        files = sorted(
            glob.glob(
                os.path.join(
                    results, f"example_{model}_n{n_ctx}_s*_{stage}.npz"
                )
            )
        )
        if files:
            rows[label] = np.load(files[0])[name]
    steps = [k for k in (1, 5, 10, 20, 30, 40) if k <= len(truth)]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            len(rows),
            len(steps),
            figsize=(1.5 * len(steps), 1.8 * len(rows)),
            squeeze=False,
            gridspec_kw={"wspace": 0.03, "hspace": 0.03},
        )
        for r, (label, volume_data) in enumerate(rows.items()):
            for c, k in enumerate(steps):
                ax = axes[r, c]
                # The first axis runs from the back of the head to the front
                ax.imshow(
                    volume_data[k - 1],
                    cmap="gray",
                    vmin=0,
                    vmax=255,
                    origin="lower",
                )
                ax.set(xticks=[], yticks=[])
                ax.spines[:].set_visible(False)
                if r == 0:
                    ax.set_title(f"Step {k}", loc="center")
            axes[r, 0].set_ylabel(label)
        fig.suptitle(STAGE_TITLES[stage], x=0.13, y=0.93, ha="left")
        _save(fig, folder, f"examples_n{n_ctx}_{stage}")
    return fig


def draw_all(
    tables: Dict[str, pd.DataFrame],
    contrasts: pd.DataFrame,
    n_ctx: int,
    horizon: int,
    results: str,
    folder: str,
    checkpoint: str = "best",
) -> list:
    """Every figure that the finished runs allow, for one of the checkpoints."""
    figures = [
        drift_curves(
            tables["metrics"], tables["floor"], n_ctx, folder, checkpoint
        ),
        training_curves(tables["history"], n_ctx, folder),
    ]
    if len(contrasts):
        figures.append(effects(contrasts, n_ctx, horizon, folder, checkpoint))
    if len(tables["activity"]):
        figures.append(
            layer_activity(tables["activity"], n_ctx, folder, checkpoint)
        )
    for stage in _stages(tables["metrics"]):
        figures.append(examples(results, n_ctx, stage, folder))
    return figures
