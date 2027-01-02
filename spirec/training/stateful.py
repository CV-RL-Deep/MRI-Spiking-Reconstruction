"""
The stateful SNN experiment: which runs it has, how they share the GPUs and
sessions, and how their results are put together.

A folder holds everything about one set of runs:
    split.json    volume names for training, validation and test
    checkpoints/  last and best epoch of every run and stage
    results/      tables, logs and example rollouts

Runs continue from that folder in a later session or on another account.
"""

import copy
import dataclasses
import glob
import hashlib
import json
import os
import queue
import random
import shutil
import time
import zipfile

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from spirec.configs.config import Config
from spirec.core.utils import set_global_seeds
from spirec.data.slice_store import SliceStore, build_store
from spirec.evaluation import drift
from spirec.models import ModelBuilder
from spirec.training.runner import (
    PACKAGE_ROOT,
    _write_atomic,
    protect_worker,
    run_queue,
    supervise,
)
from spirec.training.sequence_trainer import STAGES, SequenceTrainer

# Raise this when training itself changes, so old checkpoints are not continued.
# 2: BatchNorm averages per slice position instead of one for all slices.
PROTOCOL = 2
EVALUATION_FILES = (
    "evaluation/drift.py",
    "evaluation/metrics.py",
    "inference/encoding.py",
    "inference/position_norm.py",
    "inference/sequence.py",
)

# Spiking pairs first, so an unfinished seed already has the main comparison.
# The dense models are the fastest and fill the gap at the end of the queue.
MODELS = {
    "snn_carry": dict(architecture="spike_unet", spiking=True, carry=True),
    "twin_carry": dict(architecture="spike_unet", spiking=False, carry=True),
    "snn_reset": dict(architecture="spike_unet", spiking=True, carry=False),
    "twin_reset": dict(architecture="spike_unet", spiking=False, carry=False),
    "vanilla_unet": dict(architecture="vanilla_unet"),
    "masked_unet": dict(architecture="baseline_unet"),
}
STATE_MODELS = list(MODELS)[:4]

# Slice-events experiment: <body>_<input>_<output>, all with carried state.
# Without any slice in its input, events_only can only predict a change.
EVENT_MODELS = {
    f"{body}_{name}_{output}": dict(
        architecture="spike_unet",
        spiking=body == "snn",
        carry=True,
        inputs=inputs,
        predict_change=output == "change",
    )
    for name, inputs in (
        ("events", "events"),
        ("slices", "slices"),
        ("only", "events_only"),
        ("changes", "changes"),
    )
    for output in ("slice", "change")
    for body in ("snn", "twin")
    if not (name == "only" and output == "slice")
}

# Scaling experiment: one change at a time to snn_carry and twin_carry.
STEPS = 2
LEAK = 0.8  # Share of the membrane potential kept per step, before training
SCALES = {
    # Starts with the same memory per slice as with 2 steps: 0.8**2 = 0.894**4
    "steps4": dict(t_sim=4, initial_beta=LEAK ** (STEPS / 4)),
    # 32 * 1.75 = 56 filters: 1.90M parameters, the vanilla U-Net has 1.95M
    "wide": dict(width=1.75),
}
SCALE_MODELS = {
    f"{body}_{scale}": dict(
        architecture="spike_unet",
        spiking=body == "snn",
        carry=True,
        recompute=3,
        **change,
    )
    for scale, change in SCALES.items()
    for body in ("snn", "twin")
}

# ALIF experiment: snn_carry and twin_carry with an adaptive threshold in every
# layer. Its trace is carried between slices together with the membrane.
ALIF_MODELS = {
    f"{body}_alif": dict(
        architecture="spike_unet",
        spiking=body == "snn",
        carry=True,
        recompute=3,
        adaptive=True,
    )
    for body in ("snn", "twin")
}
CHECKPOINTS = ("best", "last")
EXAMPLES = 3  # Test volumes whose rollouts go into the small results archive


# --------------------------------------------------------------------------
# What to run
# --------------------------------------------------------------------------


def run_name(model: str, n_ctx: int, seed: int) -> str:
    return f"{model}_n{n_ctx}_s{seed}"


def parse_name(name: str) -> dict:
    model, n_ctx, seed = name.rsplit("_", 2)
    return {"model": model, "n_ctx": int(n_ctx[1:]), "seed": int(seed[1:])}


def make_runs(
    root: str,
    models: Sequence[str],
    contexts: Sequence[int],
    seeds: Sequence[int],
    base: Optional[Config] = None,
) -> Dict[str, Config]:
    """Settings of every run, in the order in which they should start."""
    runs = {}
    for seed in seeds:
        for n_ctx in contexts:
            for model in models:
                spec = {
                    **MODELS,
                    **EVENT_MODELS,
                    **SCALE_MODELS,
                    **ALIF_MODELS,
                }[model]
                config = copy.deepcopy(base or Config())
                config.seed = seed
                config.model.name = run_name(model, n_ctx, seed)
                config.model.architecture = spec["architecture"]
                config.data.neighborhood = n_ctx
                config.data.weights_dir = os.path.join(root, "checkpoints")
                config.data.results_dir = os.path.join(root, "results")
                config.model.base_filters = round(
                    config.model.base_filters * spec.get("width", 1)
                )
                config.snn.t_sim = spec.get("t_sim", STEPS)
                config.snn.initial_beta = spec.get("initial_beta", LEAK)
                config.snn.recompute_slices = spec.get("recompute", 0)
                config.snn.spiking = spec.get("spiking", True)
                config.snn.adaptive = spec.get("adaptive", False)
                config.snn.stateful_across_slices = spec.get("carry", False)
                config.encoding.inputs = spec.get("inputs", "slices")
                config.encoding.predict_change = spec.get(
                    "predict_change", False
                )
                runs[config.model.name] = config
    return runs


def split_volumes(paths: List[str], root: str, n_val: int = 15) -> dict:
    """
    Assigns volumes to training, validation and test, once per folder.

    Training and validation are the same volumes as in the earlier runs. The test
    volumes are the rest of the held-out tenth, which no run has used so far.
    """
    path = os.path.join(root, "split.json")
    names = [os.path.basename(p) for p in paths]
    if os.path.exists(path):
        with open(path) as stream:
            split = json.load(stream)
        missing = set(sum(split.values(), [])) - set(names)
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} volumes of the saved split are not in this "
                f"dataset, for example {sorted(missing)[0]}"
            )
        return split
    random.Random(42).shuffle(names)
    cut = int(0.9 * len(names))
    split = {
        "train": names[:cut],
        "val": names[cut : cut + n_val],
        "test": names[cut + n_val :],
    }
    if not split["test"]:
        raise ValueError("Too few volumes for a separate test split")
    os.makedirs(root, exist_ok=True)
    _write_atomic(path, json.dumps(split, indent=1))
    return split


def _digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True).encode()
    ).hexdigest()


def training_fingerprint(
    config: Config, split: dict, protocol: int = PROTOCOL
) -> str:
    """Settings and data that decide the trained weights, free of folder names."""
    settings = json.loads(json.dumps(dataclasses.asdict(config)))
    data = settings.pop("data")
    settings["snn"].pop("recompute_slices")  # Does not change the weights
    if not settings["snn"]["adaptive"]:
        settings["snn"].pop("adaptive")  # Older runs do not have this setting
    encoding = settings.pop("encoding")
    if encoding["inputs"].startswith("events") or encoding["predict_change"]:
        settings["encoding"] = encoding
    elif encoding["inputs"] != "slices":
        settings["encoding"] = encoding["inputs"]  # The threshold is not used
    return _digest(
        {
            "protocol": protocol,
            "settings": settings,
            "neighborhood": data["neighborhood"],
            "padded_size": data["padded_size"],
            "train": sorted(split["train"]),
            "val": sorted(split["val"]),
        }
    )


def evaluation_fingerprint(training: str, volumes: Sequence[str]) -> str:
    code = [
        hashlib.sha256((PACKAGE_ROOT / f).read_bytes()).hexdigest()
        for f in EVALUATION_FILES
    ]
    return _digest([training, sorted(volumes), code])


# --------------------------------------------------------------------------
# Worker process: trains and evaluates one model
# --------------------------------------------------------------------------


def _done_path(results_dir: str, name: str, stage: str) -> str:
    return os.path.join(results_dir, f"done_{name}_{stage}.json")


def _is_evaluated(results_dir: str, name: str, stage: str, mark: str) -> bool:
    path = _done_path(results_dir, name, stage)
    if not os.path.exists(path):
        return False
    with open(path) as stream:
        return json.load(stream)["fingerprint"] == mark


def run_worker(job_path: str) -> None:
    protect_worker()
    with open(job_path) as stream:
        job = json.load(stream)
    config = Config.from_dict(job["config"])
    split, name = job["split"], config.model.name
    results = config.data.results_dir
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Models of the same family start from the same weights for the same seed
    set_global_seeds(config.seed)
    torch.backends.cudnn.benchmark = False
    training = training_fingerprint(config, split)
    mark = evaluation_fingerprint(training, job["test_paths"])
    deadline = os.environ.get("SPIREC_DEADLINE")
    store = SliceStore(job["store"])
    trainer = SequenceTrainer(
        config,
        ModelBuilder.build(config),
        store,
        split["train"],
        split["val"],
        device,
        fingerprint=training,
        deadline=float(deadline) if deadline else None,
    )
    evaluator = None
    for stage in job["stages"]:
        start = None
        if stage == "own" and job["own_start"] == "last":
            path = SequenceTrainer.path(config, "real", "last")
            state = torch.load(path, map_location=device, weights_only=True)
            start = state["model"]
        history = trainer.fit(stage, start)
        pd.DataFrame(history).assign(**parse_name(name)).to_csv(
            os.path.join(results, f"history_{name}_{stage}.csv"), index=False
        )
        if _is_evaluated(results, name, stage, mark):
            continue
        t_start = time.time()
        if evaluator is None:
            evaluator = drift.DriftEvaluator(
                config, store, job["test_paths"], device
            )
        _evaluate(
            trainer, evaluator, stage, results, name, kinds=job["checkpoints"]
        )
        _write_atomic(
            _done_path(results, name, stage), json.dumps({"fingerprint": mark})
        )
        print(
            f"[{stage}] Rolled out {len(evaluator.names)} volumes in "
            f"{time.time() - t_start:.0f}s",
            flush=True,
        )


def _evaluate(
    trainer, evaluator, stage, results, name, epochs=None, kinds=CHECKPOINTS
) -> None:
    """
    epochs: {"last": its number} if the model already holds the only weights to
    score. Otherwise the epochs in kinds are loaded.
    """
    predictor = trainer.predict
    tables, activity = [], []
    kinds = list(epochs or kinds)
    main = kinds[0]  # Gets all extras, such as the images
    for checkpoint in kinds:
        if epochs:
            epoch = epochs[checkpoint]
        else:
            epoch = trainer.load(stage, checkpoint)["epoch"]
        contexts = ["real", "rollout"]
        if checkpoint == main and predictor.carry:
            contexts.append("wiped")
        for context in contexts:
            volumes, layers = evaluator.predict(
                predictor,
                own_context=context != "real",
                wipe=context == "wiped",
            )
            tag = {
                **parse_name(name),
                "stage": stage,
                "checkpoint": checkpoint,
                "epoch": epoch,
                "context": context,
            }
            tables.append(evaluator.score(volumes).assign(**tag))
            activity.append(layers.assign(**tag))
            if checkpoint == main and context == "rollout":
                _save_volumes(evaluator, volumes, results, f"{name}_{stage}")

    pd.concat(activity).to_csv(
        os.path.join(results, f"activity_{name}_{stage}.csv"), index=False
    )
    pd.concat(tables).to_csv(
        os.path.join(results, f"metrics_{name}_{stage}.csv"), index=False
    )


def _save_volumes(evaluator, volumes, results, label) -> None:
    """8-bit rollouts: a few for the figures, all of them for later metrics."""

    def pack(items):
        return {k: np.round(v * 255).astype(np.uint8) for k, v in items}

    os.makedirs(os.path.join(results, "volumes"), exist_ok=True)
    np.savez_compressed(
        os.path.join(results, "volumes", f"{label}.npz"),
        **pack(volumes.items()),
    )
    chosen = evaluator.names[:EXAMPLES]
    np.savez_compressed(
        os.path.join(results, f"example_{label}.npz"),
        **pack((n, volumes[n]) for n in chosen),
    )


# --------------------------------------------------------------------------
# Session: runs in the notebook
# --------------------------------------------------------------------------


def run_session(
    runs: Dict[str, Config],
    paths: List[str],
    root: str,
    store_dir: str,
    hours: Optional[float] = None,
    stages: Sequence[str] = STAGES,
    rollout_split: str = "test",
    max_volumes: Optional[int] = None,
    checkpoints: Sequence[str] = CHECKPOINTS,
    own_start: str = "best",
) -> List[str]:
    """
    Works through the runs, one per GPU at a time, until they or the hours end.

    Calling it again, also in a later session with the same root folder,
    continues where it stopped. rollout_split names the
    volumes to roll out: "val" for pilots, so that no decision is made on the test
    volumes. max_volumes limits their number. checkpoints: epochs to score.
    own_start: epoch of stage "real" that stage "own" begins with, best or last.

    Returns:
        Names of the runs that are complete.
    """
    t_start = time.time()
    config = next(iter(runs.values()))
    results = config.data.results_dir
    os.makedirs(results, exist_ok=True)
    split = split_volumes(paths, root)
    by_name = {os.path.basename(p): p for p in paths}
    known = [n for part in ("train", "val", "test") for n in split[part]]
    print("Preparing the slices...", flush=True)
    build_store([by_name[n] for n in known], config.data.padded_size, store_dir)
    store = SliceStore(store_dir)
    test = drift.testable(store, split[rollout_split], config)[:max_volumes]
    print(
        f"Volumes: {len(split['train'])} training, {len(split['val'])} "
        f"validation, {len(test)} for rollouts from '{rollout_split}' ({time.time() - t_start:.0f}s)",
        flush=True,
    )
    if not test:
        raise ValueError("No volume is deep enough for the rollout")

    prints = {n: training_fingerprint(c, split) for n, c in runs.items()}
    _refuse_other_settings(runs, prints)
    test_paths = {n: by_name[n] for n in test}
    _write_shared_results(config, store, test_paths, results)

    pending = queue.Queue()
    for item in runs.items():
        pending.put(item)

    def complete(name: str) -> bool:
        mark = evaluation_fingerprint(prints[name], test_paths)
        return all(_is_evaluated(results, name, s, mark) for s in stages)

    def start(name, config, gpu, active):
        job = {
            "config": dataclasses.asdict(config),
            "split": split,
            "store": os.path.abspath(store_dir),
            "test_paths": test_paths,
            "stages": list(stages),
            "checkpoints": list(checkpoints),
            "own_start": own_start,
        }
        supervise(
            name,
            job,
            config,
            gpu,
            active,
            is_done=lambda: complete(name),
            worker="spirec.training.stateful",
        )

    if hours is not None:
        os.environ["SPIREC_DEADLINE"] = str(t_start + 3600 * hours)
    else:
        os.environ.pop("SPIREC_DEADLINE", None)
    run_queue(pending, start)

    finished = [n for n in runs if complete(n)]
    left = [n for n in runs if n not in finished]
    print(f"Complete: {len(finished)} of {len(runs)} runs", flush=True)
    if left:
        print(f"[!] NOT FINISHED: {left}. Run again to continue.", flush=True)
    return finished


def _refuse_other_settings(runs: Dict[str, Config], prints: dict) -> None:
    """Stops before hours of work are overwritten by a run with other settings."""
    for name, config in runs.items():
        for stage in STAGES:
            path = SequenceTrainer.path(config, stage, "last")
            if not os.path.exists(path):
                continue
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["fingerprint"] != prints[name]:
                raise RuntimeError(
                    f"{path} was trained with other settings, data or an older "
                    "protocol. Restore those settings or use a new folder."
                )


def _write_shared_results(config, store, test_paths, results) -> None:
    """The floor and the true slices, which no model is needed for."""
    path = os.path.join(results, "floor.csv")
    if os.path.exists(path):
        return
    evaluator = drift.DriftEvaluator(
        config, store, test_paths, torch.device("cpu")
    )
    np.savez_compressed(
        os.path.join(results, "example_truth.npz"),
        **{
            n: np.round(evaluator.truth[n][1:] * 255).astype(np.uint8)
            for n in evaluator.names[:EXAMPLES]
        },
    )
    evaluator.score_floor().to_csv(path, index=False)


# --------------------------------------------------------------------------
# Continuing elsewhere, time estimates and archives
# --------------------------------------------------------------------------


def _progress(root: str, name: str) -> tuple:
    """Orders two copies of the same run by how far they got."""
    epochs, done = [], 0
    for stage in STAGES:
        path = os.path.join(root, "checkpoints", f"{name}_{stage}_last.pt")
        epoch = 0
        if os.path.exists(path):
            epoch = torch.load(path, map_location="cpu", weights_only=True)[
                "epoch"
            ]
        epochs.append(epoch)
        done += os.path.exists(
            _done_path(os.path.join(root, "results"), name, stage)
        )
    return (sum(epochs), done)


def restore(root: str, search: str, temp: str) -> List[str]:
    """
    Copies saved runs into root from every folder or stateful_state zip under
    search. For a run found in several places, the one that got furthest wins, so
    seeds trained on two accounts can be merged.

    Returns:
        Names of the runs that were copied.
    """
    label = os.path.basename(os.path.normpath(root))
    sources = [
        os.path.dirname(p)
        for p in glob.glob(
            os.path.join(search, "**", label, "split.json"), recursive=True
        )
    ]
    archives = glob.glob(
        os.path.join(search, "**", f"stateful_state_{label}*.zip"),
        recursive=True,
    )
    for i, archive in enumerate(sorted(archives)):
        target = os.path.join(temp, f"restored_{i}")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        sources.append(os.path.join(target, label))
    copied = []
    for source in sources:
        if not os.path.exists(os.path.join(source, "split.json")):
            continue
        with open(os.path.join(source, "split.json")) as stream:
            split = json.load(stream)
        own = os.path.join(root, "split.json")
        if os.path.exists(own):
            with open(own) as stream:
                if json.load(stream) != split:
                    raise RuntimeError(f"{source} uses another data split")
        os.makedirs(root, exist_ok=True)
        shutil.copyfile(os.path.join(source, "split.json"), own)
        names = {
            os.path.basename(p)[: -len("_real_last.pt")]
            for p in glob.glob(
                os.path.join(source, "checkpoints", "*_real_last.pt")
            )
        }
        for name in sorted(names):
            if _progress(root, name) >= _progress(source, name):
                continue
            for path in glob.glob(
                os.path.join(source, "**", f"*{name}*"), recursive=True
            ):
                target = os.path.join(root, os.path.relpath(path, source))
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copyfile(path, target)
            copied.append(name)
    return copied


def estimate(
    runs: Dict[str, Config],
    root: str,
    n_gpus: int,
    stages: Sequence[str] = STAGES,
    measured: Optional[str] = None,
) -> pd.DataFrame:
    """
    Remaining training hours of every run and when it would start and end in the
    queue. Rollouts are not included (a few minutes per run).

    Epoch times come from the folder `measured` (default: root) and are scaled if
    its epochs had another length. Runs of a model without any are left out.
    """
    goal = next(iter(runs.values())).seq.sequences_per_epoch
    seconds: Dict[str, List[float]] = {}
    finished: Dict[str, int] = {}
    for folder in dict.fromkeys([root, measured or root]):
        pattern = os.path.join(folder, "checkpoints", "*_last.pt")
        for path in glob.glob(pattern):
            history = torch.load(path, map_location="cpu", weights_only=True)[
                "history"
            ]
            name = os.path.basename(path)[: -len("_last.pt")].rsplit("_", 1)[0]
            if folder == root:
                finished[name] = finished.get(name, 0) + len(history)
            # The first epoch of a process includes one-time setup on the GPU
            for h in history[1:] or history:
                fixed = h["epoch_seconds"] - h["train_seconds"]
                seconds.setdefault(parse_name(name)["model"], []).append(
                    h["train_seconds"] * goal / h["sequences"] + fixed
                )
    free = [0.0] * max(1, n_gpus)
    rows = []
    for name, config in runs.items():
        model = parse_name(name)["model"]
        if model not in seconds:
            continue
        total = sum(
            {"real": config.seq.epochs_real, "own": config.seq.epochs_own}[s]
            for s in stages
        )
        left = max(0, total - finished.get(name, 0))
        hours = left * float(np.median(seconds[model])) / 3600
        gpu = int(np.argmin(free))
        rows.append(
            {
                "run": name,
                "gpu": gpu,
                "hours": hours,
                "start": free[gpu],
                "end": free[gpu] + hours,
            }
        )
        free[gpu] += hours
    return pd.DataFrame(rows)


def load_results(root: str) -> Dict[str, pd.DataFrame]:
    """All result tables of a folder, one row per measurement."""
    results = os.path.join(root, "results")

    def read(kind: str) -> pd.DataFrame:
        files = sorted(glob.glob(os.path.join(results, f"{kind}_*.csv")))
        frames = [pd.read_csv(f) for f in files]
        return (
            pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        )

    return {
        "metrics": read("metrics"),
        "activity": read("activity"),
        "history": read("history"),
        "floor": pd.read_csv(os.path.join(results, "floor.csv")),
    }


def pack(root: str, run_info: dict, out_dir: str = ".") -> Dict[str, str]:
    """
    Writes two archives: results (small, for sharing) and state (everything
    needed to continue, without the full set of rollouts).
    """
    label = os.path.basename(os.path.normpath(root))
    _write_atomic(
        os.path.join(root, "run_info.json"), json.dumps(run_info, indent=2)
    )
    files = [p for p in sorted(Path(root).rglob("*")) if p.is_file()]
    files = [p for p in files if "volumes" not in p.parts]
    out = {}
    for kind in ("results", "state"):
        path = os.path.join(out_dir, f"stateful_{kind}_{label}.zip")
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in files:
                if kind == "results" and p.suffix == ".pt":
                    continue
                zf.write(p, os.path.join(label, p.relative_to(root)))
        out[kind] = path
    return out
