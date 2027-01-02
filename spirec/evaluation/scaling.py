"""The scaling experiment: more steps per slice, and a larger network."""

import glob
import os

from typing import Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch

from spirec.configs.config import Config
from spirec.evaluation.stateful_figures import (
    FLOOR_STYLE,
    RC,
    STAGE_TITLES,
    _save,
)
from spirec.training import stateful

GPU_LIMIT_GB = 14.0  # A T4 has 14.7 GB, and PyTorch reserves more than it uses
HOURS_LIMIT = 28.0  # Session hours for the whole experiment
SCORING_HOURS = 1.0

LABELS = {"steps4": "4 steps", "wide": "Larger network"}
SPIKES = {
    scale: f"Spikes, {label.lower()} (SNN - Twin)"
    for scale, label in LABELS.items()
}
CONTRASTS = {
    "Spikes, reference (SNN - Twin)": {"snn_carry": 1, "twin_carry": -1},
    **{
        SPIKES[s]: {f"snn_{s}": 1, f"twin_{s}": -1}
        for s in LABELS
    },
    **{
        f"Change of the gap, {label.lower()} (interaction)": {
            f"snn_{s}": 1,
            f"twin_{s}": -1,
            "snn_carry": -1,
            "twin_carry": 1,
        }
        for s, label in LABELS.items()
    },
    **{
        f"{label} in the {name} (scaled - reference)": {
            f"{body}_{s}": 1,
            f"{body}_carry": -1,
        }
        for s, label in LABELS.items()
        for body, name in (("snn", "SNN"), ("twin", "twin"))
    },
    "SNN, larger network - vanilla U-Net": {"snn_wide": 1, "vanilla_unet": -1},
}


def check_report(
    check_root: str,
    runs: Dict[str, Config],
    n_gpus: int,
    temp: str,
    hours_limit: float = HOURS_LIMIT,
) -> Tuple[bool, pd.DataFrame, str]:
    """
    Applies the stop rule of the plan to the short check runs: does every model
    fit on the GPU, and the whole experiment in the hours?

    temp: an empty folder, so that epochs trained already count as well.
    """
    models = {stateful.parse_name(n)["model"] for n in runs}
    rows = {}
    for path in glob.glob(os.path.join(check_root, "checkpoints", "*_last.pt")):
        history = torch.load(path, map_location="cpu", weights_only=True)["history"]
        name = os.path.basename(path)[: -len("_last.pt")].rsplit("_", 1)[0]
        model = stateful.parse_name(name)["model"]
        peak = max(h["gpu_gb"] for h in history)
        rows[model] = max(peak, rows.get(model, 0.0))
    missing = sorted(models - set(rows))
    if missing:
        return False, pd.DataFrame(), f"STOP: no check result for {missing}"
    plan = stateful.estimate(runs, temp, n_gpus, measured=check_root)
    plan["model"] = [stateful.parse_name(n)["model"] for n in plan["run"]]
    table = plan.groupby("model", sort=False)["hours"].first().to_frame("gpu_hours_per_run")
    table.insert(0, "gpu_gb", pd.Series(rows))
    total = float(plan["end"].max()) + SCORING_HOURS
    problems = [
        f"{m} needs {gb:.1f} GB" for m, gb in rows.items() if gb > GPU_LIMIT_GB
    ]
    if total > hours_limit:
        problems.append(f"the experiment would take {total:.1f} session hours")
    text = (
        f"Estimated session hours for all {len(runs)} runs, scoring included: "
        f"{total:.1f}. "
    )
    if problems:
        return False, table, text + "STOP: " + "; ".join(problems)
    return True, table, text + "The full run can start."


def verdicts(contrasts: pd.DataFrame, horizon: int, stage: str) -> Dict[str, str]:
    """The decision rule of the plan, for each setting."""
    part = contrasts[
        (contrasts["horizon"] == horizon) & (contrasts["stage"] == stage)
    ].set_index(["measure", "contrast"])
    out = {}
    for scale, contrast in SPIKES.items():
        label = LABELS[scale]
        if ("drift", contrast) not in part.index:
            out[label] = "Not decided: runs are missing"
            continue
        drift = part.loc[("drift", contrast)]
        ssim = part.loc[("rollout_ssim", contrast)]
        if not (drift["reliable"] and drift["effect"] < 0):
            out[label] = (
                "Hypothesis not supported: the SNN does not drift reliably "
                "less than its twin"
            )
        elif ssim["reliable"] and ssim["effect"] < 0:
            out[label] = (
                "Hypothesis not supported: the SNN drifts less, but its "
                "rollout SSIM is reliably lower"
            )
        else:
            out[label] = "Hypothesis supported"
        if drift["n_seeds"] < 3:
            out[label] += f" (only {drift['n_seeds']} seeds so far)"
    return out


def figure(metrics: pd.DataFrame, floor: pd.DataFrame, folder: str):
    """Rollout SSIM and drift by step in stage 1. Columns: setting."""
    part = metrics[metrics["stage"] == "real"]
    mean = part.groupby(["model", "context", "k"])["SSIM"].mean()
    have = set(part["model"])
    base = floor[floor["context"] == "rollout"].groupby("k")["SSIM"].mean()
    columns = {"carry": "Reference: 2 steps, 0.62M", "steps4": "4 steps, 0.62M",
               "wide": "2 steps, 1.90M"}
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            2, 3, figsize=(11, 6.2), sharex=True, sharey="row"
        )
        for col, (scale, title) in zip(axes.T, columns.items()):
            styles = {
                f"snn_{scale}": ("SNN", "#257de0", "-"),
                f"twin_{scale}": ("Non-spiking twin", "#f47230", "-"),
                "vanilla_unet": ("Vanilla U-Net", "#444444", (0, (1, 1.5))),
            }
            for model, (label, color, ls) in styles.items():
                if model not in have:
                    continue
                own = mean[model, "rollout"]
                look = dict(color=color, ls=ls, lw=2, label=label)
                col[0].plot(own.index, own, **look)
                col[1].plot(own.index, mean[model, "real"] - own, **look)
            col[0].plot(base.index, base, **FLOOR_STYLE)
            col[0].set_title(title)
            col[1].set_xlabel("Rollout step")
        axes[0, 0].set_ylabel("Rollout SSIM (higher is better)")
        axes[1, 0].set_ylabel("Drift (lower is better)")
        fig.suptitle(STAGE_TITLES["real"], fontsize=10)
        fig.tight_layout()
        handles = {}
        for ax in axes[0]:
            for h, name in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(name, h)
        fig.legend(
            handles.values(), handles.keys(),
            loc="upper center", bbox_to_anchor=(0.5, 0.01), ncol=4,
        )
        _save(fig, folder, "scaling_rollouts")
    return fig
