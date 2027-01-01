"""
Completes the first full experiment after the BatchNorm correction.

Those runs were trained with one shared average per layer. Training itself never
used the averages, so stage "real" stays valid. Stage "own" of the carry models
does not: it started from an epoch that the averages had chosen. Here it is
trained again, from the last epoch of stage "real". Then the last epoch of both
stages is scored for all six models, with averages per slice position.

The folder of the original runs is only read.
"""

import dataclasses
import glob
import json
import os
import queue
import shutil
import time

from copy import deepcopy
from typing import Dict, List, Sequence

import pandas as pd
import torch

from spirec.configs.config import Config
from spirec.core.utils import set_global_seeds
from spirec.data.slice_store import SliceStore, build_store
from spirec.evaluation import drift
from spirec.models import ModelBuilder
from spirec.training import stateful
from spirec.training.runner import (
    _write_atomic,
    protect_worker,
    run_queue,
    supervise,
)
from spirec.training.sequence_trainer import STAGES, SequenceTrainer

OLD_PROTOCOL = 1
# Sequences of 8 per position average. The original 10 batches are few for one
# position, whose average sees an eighth of the slices of a shared one
CALIBRATION_BATCHES = 40


def _old_weights(config: Config, stage: str, mark: str, device) -> dict:
    """Last epoch of an original run, if it belongs to these settings."""
    path = SequenceTrainer.path(config, stage, "last")
    state = torch.load(path, map_location=device, weights_only=True)
    if state["fingerprint"] != mark:
        raise RuntimeError(f"{path} belongs to a run with other settings")
    return state


def run_worker(job_path: str) -> None:
    protect_worker()
    with open(job_path) as stream:
        job = json.load(stream)
    config = Config.from_dict(job["config"])
    source = Config.from_dict(job["source"])
    split, name = job["split"], config.model.name
    results = config.data.results_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_global_seeds(config.seed)
    torch.backends.cudnn.benchmark = False
    old = stateful.training_fingerprint(source, split, OLD_PROTOCOL)
    store = SliceStore(job["store"])
    trainer = SequenceTrainer(
        config,
        ModelBuilder.build(config),
        store,
        split["train"],
        split["val"],
        device,
        fingerprint=job["training"],
    )
    evaluator = drift.DriftEvaluator(config, store, job["test_paths"], device)
    for stage in STAGES:
        t_start = time.time()
        if stage == "own" and trainer.predict.carry:
            start = _old_weights(source, "real", old, device)["model"]
            history = trainer.fit("own", start=start)
            pd.DataFrame(history).assign(**stateful.parse_name(name)).to_csv(
                os.path.join(results, f"history_{name}_own.csv"), index=False
            )
            t_start = time.time()
            epoch = trainer.load("own", "last")["epoch"]
        else:
            state = _old_weights(source, stage, old, device)
            trainer.model.load_state_dict(state["model"])
            trainer.predict.remember()
            trainer.calibrate(stage)
            epoch = state["epoch"]
        stateful._evaluate(
            trainer, evaluator, stage, results, name, epochs={"last": epoch}
        )
        print(f"[{stage}] Scored in {time.time() - t_start:.0f}s", flush=True)
    _write_atomic(job["done"], json.dumps({"fingerprint": job["mark"]}))


def run(
    runs: Dict[str, Config],
    paths: List[str],
    source: str,
    root: str,
    store_dir: str,
) -> None:
    """
    Trains and scores everything that is missing, one run per GPU at a time.
    Calling it again continues where it stopped.

    runs: settings of the original runs (stateful.make_runs).
    source: their folder. root: folder for the new results.
    """
    with open(os.path.join(source, "split.json")) as stream:
        split = json.load(stream)
    results = os.path.join(root, "results")
    os.makedirs(results, exist_ok=True)
    shutil.copyfile(
        os.path.join(source, "split.json"), os.path.join(root, "split.json")
    )
    by_name = {os.path.basename(p): p for p in paths}
    known = [n for part in ("train", "val", "test") for n in split[part]]
    missing = [n for n in known if n not in by_name]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} volumes of these runs are not in this dataset, for "
            f"example {missing[0]}"
        )
    config = next(iter(runs.values()))
    print("Preparing the slices...", flush=True)
    build_store([by_name[n] for n in known], config.data.padded_size, store_dir)
    store = SliceStore(store_dir)
    test_paths = {
        n: by_name[n] for n in drift.testable(store, split["test"], config)
    }
    stateful._write_shared_results(config, store, test_paths, results)
    _copy_histories(runs, source, results)

    jobs, pending = {}, queue.Queue()
    for name, original in runs.items():
        original = deepcopy(original)
        original.data.weights_dir = os.path.join(source, "checkpoints")
        new = deepcopy(original)
        new.data.weights_dir = os.path.join(root, "checkpoints")
        new.data.results_dir = results
        new.seq.bn_calibration_batches = CALIBRATION_BATCHES
        training = stateful.training_fingerprint(new, split)
        jobs[name] = {
            "config": dataclasses.asdict(new),
            "source": dataclasses.asdict(original),
            "split": split,
            "store": os.path.abspath(store_dir),
            "test_paths": test_paths,
            "training": training,
            "mark": stateful.evaluation_fingerprint(training, test_paths),
            "done": os.path.join(results, f"done_{name}.json"),
        }
    # The long ones first, so that no GPU waits for the other at the end
    for name in sorted(runs, key=lambda n: not runs[n].snn.stateful_across_slices):
        pending.put((name, Config.from_dict(jobs[name]["config"])))

    def is_done(name: str) -> bool:
        if not os.path.exists(jobs[name]["done"]):
            return False
        with open(jobs[name]["done"]) as stream:
            return json.load(stream)["fingerprint"] == jobs[name]["mark"]

    def start(name, config, gpu, active):
        supervise(
            name,
            jobs[name],
            config,
            gpu,
            active,
            is_done=lambda: is_done(name),
            worker="spirec.training.stage_two",
        )

    os.environ.pop("SPIREC_DEADLINE", None)
    run_queue(pending, start)
    left = [n for n in runs if not is_done(n)]
    if left:
        raise RuntimeError(f"Not finished: {left}. Run this cell again")
    print(f"Complete: {len(runs)} of {len(runs)} runs", flush=True)


def _copy_histories(runs: Sequence[str], source: str, results: str) -> None:
    """Training curves of everything that is not trained again."""
    for path in glob.glob(os.path.join(source, "results", "history_*.csv")):
        label = os.path.basename(path)[len("history_") : -len(".csv")]
        name, stage = label.rsplit("_", 1)
        carry = stateful.MODELS[stateful.parse_name(name)["model"]].get("carry")
        if name in runs and not (carry and stage == "own"):
            shutil.copyfile(path, os.path.join(results, os.path.basename(path)))
