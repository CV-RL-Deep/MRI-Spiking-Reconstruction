"""
The ALIF experiment: does an adaptive threshold change how spiking networks drift?

snn_alif and twin_alif differ from snn_carry and twin_carry only in the neuron.
"""

from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd

from spirec.evaluation.stateful_figures import (
    FLOOR_STYLE,
    RC,
    STAGE_TITLES,
    _save,
)

HOURS_LIMIT = 7.0  # Session hours for the whole experiment

SPIKES = "Spikes, ALIF (SNN-ALIF - Twin-ALIF)"
ADAPTATION = "Adaptive threshold, in the SNN (SNN-ALIF - SNN-PLIF)"
CONTRASTS = {
    SPIKES: {"snn_alif": 1, "twin_alif": -1},
    ADAPTATION: {"snn_alif": 1, "snn_carry": -1},
    "Adaptive threshold, in the twin (Twin-ALIF - Twin-PLIF)": {
        "twin_alif": 1,
        "twin_carry": -1,
    },
    "Spikes, PLIF (SNN-PLIF - Twin-PLIF)": {"snn_carry": 1, "twin_carry": -1},
    "Change of the gap by ALIF (interaction)": {
        "snn_alif": 1,
        "twin_alif": -1,
        "snn_carry": -1,
        "twin_carry": 1,
    },
    "SNN-ALIF - vanilla U-Net": {"snn_alif": 1, "vanilla_unet": -1},
}
QUESTIONS = {
    "Do spikes limit drift with ALIF neurons?": SPIKES,
    "Does ALIF limit drift better than PLIF in the SNN?": ADAPTATION,
}
STYLE = {
    "snn_alif": ("SNN, ALIF", "#257de0", "-"),
    "snn_carry": ("SNN, PLIF", "#257de0", (0, (4, 2))),
    "twin_alif": ("Twin, ALIF", "#f47230", "-"),
    "twin_carry": ("Twin, PLIF", "#f47230", (0, (4, 2))),
    "vanilla_unet": ("Vanilla U-Net", "#444444", (0, (1, 1.5))),
}


def verdicts(contrasts: pd.DataFrame, horizon: int, stage: str) -> Dict[str, str]:
    """
    Yes needs reliably less drift without a reliably lower rollout SSIM, because
    a model that is poor from the first slice on also drifts little.
    """
    part = contrasts[
        (contrasts["horizon"] == horizon) & (contrasts["stage"] == stage)
    ].set_index(["measure", "contrast"])
    out = {}
    for question, contrast in QUESTIONS.items():
        if ("drift", contrast) not in part.index:
            out[question] = "Not decided: runs are missing"
            continue
        drift = part.loc[("drift", contrast)]
        ssim = part.loc[("rollout_ssim", contrast)]
        if not (drift["reliable"] and drift["effect"] < 0):
            answer = "No: drift is not reliably lower"
        elif ssim["reliable"] and ssim["effect"] < 0:
            answer = "No: drift is lower, but rollout SSIM is reliably lower too"
        else:
            answer = "Yes"
        if drift["n_seeds"] < 3:
            answer += f" (only {drift['n_seeds']} seeds so far)"
        out[question] = answer
    return out


def collapse_table(metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Brightness of the generated brain minus the true one, for every seed. Above
    0 is the white-out, below 0 the fade to black. Shows whether the direction
    belongs to the neuron or changes with the seed.
    """
    part = metrics[
        (metrics["context"] == "rollout") & metrics["k"].isin([1, 5, 10, 20, 40])
    ].dropna(subset=["Brightness_error"])
    return part.pivot_table(
        index=["stage", "model", "seed"], columns="k", values="Brightness_error"
    )


def figure(metrics: pd.DataFrame, floor: pd.DataFrame, folder: str):
    """Rollout SSIM and drift by step. Columns: training stage."""
    mean = metrics.groupby(["stage", "model", "context", "k"])["SSIM"].mean()
    have = set(mean.index.droplevel("k"))
    stages = [s for s in STAGE_TITLES if s in set(metrics["stage"])]
    base = floor[floor["context"] == "rollout"].groupby("k")["SSIM"].mean()
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            2,
            len(stages),
            figsize=(4.75 * len(stages), 6.4),
            sharex=True,
            sharey="row",
            squeeze=False,
        )
        for col, stage in zip(axes.T, stages):
            for model, (label, color, ls) in STYLE.items():
                if (stage, model, "rollout") not in have:
                    continue
                own = mean[stage, model, "rollout"]
                look = dict(color=color, ls=ls, lw=2, label=label)
                col[0].plot(own.index, own, **look)
                col[1].plot(own.index, mean[stage, model, "real"] - own, **look)
            col[0].plot(base.index, base, **FLOOR_STYLE)
            col[0].set_title(STAGE_TITLES[stage])
            col[1].set_xlabel("Rollout step")
        axes[0, 0].set_ylabel("Rollout SSIM (higher is better)")
        axes[1, 0].set_ylabel("Drift (lower is better)")
        fig.tight_layout()
        handles = {}
        for ax in axes[0]:
            for h, name in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(name, h)
        fig.legend(
            handles.values(),
            handles.keys(),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.01),
            ncol=3,
        )
        _save(fig, folder, "alif_rollouts")
    return fig
