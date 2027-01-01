"""
Does BatchNorm handicap the models that carry state? A check on saved weights.

In training every slice is normalised with the statistics of its own batch. At
inference one saved average serves all slices, although the state of a carry model
fills up from empty, so its first slices have other statistics than later ones.

The same weights are scored with three kinds of statistics:
    shared    the saved average, as in the experiment
    batch     those of the current batch, as in training (a diagnosis only: the
              result for one volume then depends on the others in the batch)
    position  one average for each slice since the state was empty, computed on
              training volumes: a correction that needs no retraining. Later
              slices than a training sequence has use the average of its last
              one: the leak has replaced nearly all of the state by then

For a model that resets its state, "position" should change nothing: every
position sees the same mixture of anatomy.
"""

import dataclasses
import json
import os
import queue
import time

from copy import deepcopy
from itertools import islice
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from spirec.configs.config import Config
from spirec.data.slice_store import Plan, SliceStore, build_store
from spirec.evaluation import drift
from spirec.inference.position_norm import NORMS, NormPredictor
from spirec.models import ModelBuilder
from spirec.training.runner import (
    _write_atomic,
    protect_worker,
    run_queue,
    supervise,
)
from spirec.training.sequence_trainer import SequenceTrainer
from spirec.training.stateful import parse_name, training_fingerprint

CHECKPOINTS = ("last", "best")
STAGE = "real"
PROTOCOL = 1  # The runs to check were trained with one shared average
MIN_COST = 0.1  # Smaller effects of the statistics, relative to the error, are noise
CARRY_PAIRS = {"snn_carry": "snn_reset", "twin_carry": "twin_reset"}


# --------------------------------------------------------------------------
# Worker process: scores one run
# --------------------------------------------------------------------------


def mixed_plan(
    store: SliceStore, names: Sequence[str], config: Config
) -> Plan:
    """
    Evenly spaced sequences without augmentation, in a fixed random order: in
    training, too, a batch mixes volumes.
    """
    plan = store.val_plan(names, config)
    order = np.random.default_rng(0).permutation(len(plan))
    return Plan(
        names=[plan.names[i] for i in order],
        **{
            f.name: getattr(plan, f.name)[order]
            for f in dataclasses.fields(Plan)
            if f.name != "names"
        },
    )


@torch.no_grad()
def step_errors(
    predictor: NormPredictor,
    store: SliceStore,
    plan: Plan,
    config: Config,
    device: torch.device,
    amp: bool,
) -> List[float]:
    """Mean absolute error of each slice of a sequence, all context real."""
    predictor.model.eval()
    total, count = 0, 0
    for slices, inside in store.batches(plan, config, device):
        with torch.autocast(device.type, enabled=amp):
            preds = predictor.run(slices, inside)
        err = (preds - slices[:, config.seq.max_context :]).abs()
        total = total + err.mean(dim=(2, 3)).double().sum(0)
        count += len(slices)
    return (total / count).tolist()


def _paths(results: str, part: str, name: str) -> Dict[str, str]:
    return {
        kind: os.path.join(results, f"{kind}_{part}_{name}.{ext}")
        for kind, ext in (
            ("errors", "csv"),
            ("metrics", "csv"),
            ("done", "json"),
        )
    }


def run_worker(job_path: str) -> None:
    protect_worker()
    with open(job_path) as stream:
        job = json.load(stream)
    config = Config.from_dict(job["config"])
    split, part, name = job["split"], job["part"], config.model.name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    amp = config.train.use_amp and device.type == "cuda"
    store = SliceStore(job["store"])
    out = _paths(config.data.results_dir, part, name)
    fingerprint = training_fingerprint(config, split, PROTOCOL)
    t_start = time.time()

    evaluator = drift.DriftEvaluator(config, store, job["paths"], device)
    errors, metrics = [], []
    for checkpoint in CHECKPOINTS:
        path = SequenceTrainer.path(config, STAGE, checkpoint)
        state = torch.load(path, map_location=device, weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise RuntimeError(f"{path} belongs to a run with other settings")
        model = ModelBuilder.build(config).to(device)
        model.load_state_dict(state["model"])
        predictor = NormPredictor(model, config)
        # Sequences that no training or earlier calibration has used
        plan = store.train_plan(split["train"], config, 0, 10**6 + 1)
        predictor.calibrate(
            islice(store.batches(plan, config, device), job["batches"]), amp
        )
        tag = {
            **parse_name(name),
            "stage": STAGE,
            "checkpoint": checkpoint,
            "epoch": state["epoch"],
        }
        for norm in job["norms"]:
            predictor.use(norm)
            if part == "val":
                for data in ("train", "val"):
                    names = split[data][: len(split["val"])]
                    steps = step_errors(
                        predictor,
                        store,
                        mixed_plan(store, names, config),
                        config,
                        device,
                        amp,
                    )
                    errors += [
                        {**tag, "norm": norm, "data": data, "step": i, "L1": e}
                        for i, e in enumerate(steps, start=1)
                    ]
            for context in ("real", "rollout"):
                volumes, _ = evaluator.predict(
                    predictor, own_context=context == "rollout"
                )
                metrics.append(
                    evaluator.score(volumes).assign(
                        **tag, norm=norm, context=context
                    )
                )
    if errors:
        pd.DataFrame(errors).to_csv(out["errors"], index=False)
    pd.concat(metrics).to_csv(out["metrics"], index=False)
    _write_atomic(out["done"], json.dumps({"fingerprint": fingerprint}))
    print(f"[{part}] Scored in {time.time() - t_start:.0f}s", flush=True)


# --------------------------------------------------------------------------
# Session: runs in the notebook
# --------------------------------------------------------------------------


def run_check(
    runs: Dict[str, Config],
    paths: List[str],
    root: str,
    results: str,
    store_dir: str,
    part: str = "val",
    norms: Sequence[str] = NORMS,
    batches: int = 40,
) -> pd.DataFrame:
    """
    Scores the finished runs in root, one per GPU at a time. Nothing in root is
    changed, and runs that are already scored are skipped.

    part: volumes to roll out. "val" also compares single slices of training and
    validation volumes. "test" is for the correction, once it has been chosen.

    Returns:
        The rollout metrics of all runs.
    """
    with open(os.path.join(root, "split.json")) as stream:
        split = json.load(stream)
    os.makedirs(results, exist_ok=True)
    by_name = {os.path.basename(p): p for p in paths}
    known = [n for group in ("train", "val", "test") for n in split[group]]
    missing = [n for n in known if n not in by_name]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} volumes of these runs are not in this dataset, for "
            f"example {missing[0]}"
        )
    config = next(iter(runs.values()))
    print("Preparing the slices...", flush=True)
    build_store([by_name[n] for n in known], config.data.padded_size, store_dir)
    volumes = drift.testable(SliceStore(store_dir), split[part], config)
    print(f"{len(volumes)} volumes for rollouts from '{part}'", flush=True)

    pending = queue.Queue()
    for name, config in runs.items():
        config = deepcopy(config)
        config.data.results_dir = results
        config.data.weights_dir = os.path.join(root, "checkpoints")
        pending.put((name, config))

    def is_done(name: str, config: Config) -> bool:
        path = _paths(results, part, name)["done"]
        if not os.path.exists(path):
            return False
        with open(path) as stream:
            mark = json.load(stream)["fingerprint"]
        return mark == training_fingerprint(config, split, PROTOCOL)

    def start(name, config, gpu, active):
        job = {
            "config": dataclasses.asdict(config),
            "split": split,
            "store": os.path.abspath(store_dir),
            "paths": {n: by_name[n] for n in volumes},
            "part": part,
            "norms": list(norms),
            "batches": batches,
        }
        supervise(
            name,
            job,
            config,
            gpu,
            active,
            is_done=lambda: is_done(name, config),
            worker="spirec.evaluation.norm_check",
        )

    run_queue(pending, start)
    left = [n for n, c in runs.items() if not is_done(n, c)]
    if left:
        raise RuntimeError(f"Not scored: {left}. Run this cell again")
    return load(results, part, "metrics", runs)


def load(
    results: str, part: str, kind: str, runs: Sequence[str]
) -> pd.DataFrame:
    return pd.concat(
        [pd.read_csv(_paths(results, part, n)[kind]) for n in runs],
        ignore_index=True,
    )


# --------------------------------------------------------------------------
# Reading the result
# --------------------------------------------------------------------------


def gap_table(errors: pd.DataFrame) -> pd.DataFrame:
    """
    Splits what a run loses between training and inference into two parts.

    from_norm: same validation slices, shared instead of batch statistics.
    from_data: batch statistics both times, validation instead of training slices.
    fixed: share of from_norm that the averages per position remove.
    """
    keys = ["checkpoint", "model", "seed"]
    wide = errors.groupby(keys + ["data", "norm"])["L1"].mean()
    wide = wide.unstack(["data", "norm"])
    out = pd.DataFrame(
        {
            "train_batch": wide["train"]["batch"],
            "val_batch": wide["val"]["batch"],
            "val_position": wide["val"]["position"],
            "val_shared": wide["val"]["shared"],
        }
    )
    out["from_norm"] = out["val_shared"] - out["val_batch"]
    out["from_data"] = out["val_batch"] - out["train_batch"]
    out["fixed"] = (out["val_shared"] - out["val_position"]) / out["from_norm"]
    return out.reset_index()


def conclusion(gaps: pd.DataFrame, checkpoint: str = "last") -> dict:
    """
    The rule, fixed before the check was run. For a carry model the cause is
    confirmed if, in every seed, the statistics add at least 10% to the error,
    more than the change of data does and more than in its reset partner. The correction works if it also removes
    more than half of that cost in every seed.
    """
    part = gaps[gaps["checkpoint"] == checkpoint].set_index(["model", "seed"])
    out = {}
    for model, partner in CARRY_PAIRS.items():
        if not {model, partner} <= set(part.index.get_level_values("model")):
            continue
        own, other = part.loc[model], part.loc[partner]
        seeds = own.index.intersection(other.index)
        own, other = own.loc[seeds], other.loc[seeds]
        cost = own["from_norm"]
        cause = (
            (cost > MIN_COST * own["val_batch"])
            & (cost > own["from_data"])
            & (cost > other["from_norm"])
        )
        confirmed = bool(len(seeds) and cause.all())
        out[model] = {
            "confirmed": confirmed,
            "fixed": confirmed and bool((own["fixed"] > 0.5).all()),
            "seeds": len(seeds),
        }
    return out


def contrasts_by_norm(metrics: pd.DataFrame) -> pd.DataFrame:
    """The contrasts of the experiment, for every kind of statistics."""
    return pd.concat(
        [
            drift.contrast_table(drift.volume_table(part)).assign(norm=norm)
            for norm, part in metrics.groupby("norm")
        ],
        ignore_index=True,
    )


def summary(metrics: pd.DataFrame, horizon: Optional[int] = None):
    """Mean drift and rollout SSIM per model, checkpoint and statistics."""
    frames = [
        drift.volume_table(part).assign(norm=norm)
        for norm, part in metrics.groupby("norm")
    ]
    table = pd.concat(frames)
    table = table[table["measure"].isin(["drift", "rollout_ssim", "real_ssim"])]
    if horizon is not None:
        table = table[table["horizon"] == horizon]
    keys = ["checkpoint", "horizon", "measure", "model"]
    return table.groupby(keys + ["norm"])["value"].mean().unstack("norm")
