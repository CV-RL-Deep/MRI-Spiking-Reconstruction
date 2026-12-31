"""Figures of the BatchNorm check, drawn from its saved tables only."""

import matplotlib.pyplot as plt
import pandas as pd

from spirec.evaluation.stateful_figures import RC, STYLE, _legend_below, _save

NORM_STYLE = {
    "shared": ("One shared average (as in the experiment)", "#f47230", "-"),
    "batch": ("Batch statistics (as in training)", "#444444", (0, (1, 1.5))),
    "position": ("Average per slice position (correction)", "#257de0", "-"),
}


def draw_steps(errors: pd.DataFrame, folder: str, checkpoint: str = "last"):
    """Error of each slice since the state was empty, validation volumes."""
    part = errors[
        (errors["checkpoint"] == checkpoint) & (errors["data"] == "val")
    ]
    models = [m for m in STYLE if m in set(part["model"])]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            2, 3, figsize=(9, 4.8), sharex=True, sharey=True, squeeze=False
        )
        for ax in axes.flat[len(models) :]:
            ax.set_visible(False)
        for ax, model in zip(axes.flat, models):
            for norm, (label, color, ls) in NORM_STYLE.items():
                rows = part[(part["model"] == model) & (part["norm"] == norm)]
                mean = rows.groupby("step")["L1"].mean()
                for _, seed in rows.groupby("seed"):
                    ax.plot(seed["step"], seed["L1"], color=color, lw=0.6, alpha=0.4)
                ax.plot(mean.index, mean, color=color, ls=ls, lw=2, label=label)
            ax.set_title(STYLE[model][0])
            ax.set_yscale("log")
        for ax in axes[:, 0]:
            ax.set_ylabel("Mean absolute error (log)")
        for ax in axes[-1]:
            ax.set_xlabel("Slices since the state was empty")
        fig.tight_layout()
        _legend_below(fig, axes[0, 0])
        _save(fig, folder, f"norm_steps_{checkpoint}")
        plt.show()
        plt.close(fig)


def draw_rollouts(
    metrics: pd.DataFrame, folder: str, label: str, checkpoint: str = "last"
):
    """Rollout SSIM and drift of all models, one column per normalisation."""
    part = metrics[metrics["checkpoint"] == checkpoint]
    norms = [n for n in NORM_STYLE if n in set(part["norm"])]
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            2,
            len(norms),
            figsize=(3.6 * len(norms) + 1, 5.6),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for column, norm in zip(axes.T, norms):
            mean = (
                part[part["norm"] == norm]
                .groupby(["model", "context", "k"])["SSIM"]
                .mean()
            )
            for model, (name, color, ls) in STYLE.items():
                if model not in mean.index.get_level_values("model"):
                    continue
                own = mean[model]["rollout"]
                style = dict(color=color, ls=ls, lw=2, label=name)
                column[0].plot(own.index, own, **style)
                column[1].plot(own.index, mean[model]["real"] - own, **style)
            column[0].set_title(NORM_STYLE[norm][0].split(" (")[0])
            column[1].set_xlabel("Rollout step")
        axes[0, 0].set_ylabel("Rollout SSIM (higher is better)")
        axes[1, 0].set_ylabel("Drift: SSIM lost to own context")
        fig.tight_layout()
        _legend_below(fig, axes[0, 0])
        _save(fig, folder, f"norm_rollouts_{label}_{checkpoint}")
        plt.show()
        plt.close(fig)
