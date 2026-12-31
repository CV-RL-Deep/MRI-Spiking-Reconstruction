"""
Crash-safe experiment runner.

Every model trains in its own process, one model per GPU. All state is written
to disk after each epoch, so a process that dies (out of memory, CUDA fault) is
restarted from its last finished epoch and never takes the notebook with it.
"""

import copy
import dataclasses
import faulthandler
import glob
import hashlib
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import psutil
import torch

from torch.utils.data import DataLoader

from spirec.configs.config import Config
from spirec.core.utils import set_global_seeds
from spirec.data.cache import ActiveLoader, StaticLoader, VolumeLoader
from spirec.data.dataset import (
    AutoregressiveSliceDataset,
    SequentialValidationDataset,
    collate_autoregressive,
)
from spirec.evaluation.metrics import calculate_step_metrics
from spirec.inference.rollout import VolumeReconstructor
from spirec.models import ModelBuilder
from spirec.training.trainer import Trainer

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
MAX_RESTARTS = 3  # Consecutive crashes allowed without a new finished epoch
OUT_OF_TIME = 75  # Exit code of a worker that stopped to fit the session

# Workers search for modules in the same order as this process. PYTHONPATH can't
# do that: it puts site-packages before the standard library, and an outdated
# backport there (Kaggle ships one of pathlib) then breaks every import.
WORKER_CODE = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]); "
    "from importlib import import_module; "
    "import_module(sys.argv[3]).run_worker(sys.argv[2])"
)


def _write_atomic(path: str, text: str) -> None:
    with open(path + ".tmp", "w") as stream:
        stream.write(text)
    os.replace(path + ".tmp", path)


def _fingerprint(job: dict) -> str:
    """Identifies settings, data and code, so only matching runs are resumed."""
    digest = hashlib.sha256(json.dumps(job, sort_keys=True).encode())
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _paths(results_dir: str, name: str) -> Dict[str, str]:
    return {
        "job": os.path.join(results_dir, f"job_{name}.json"),
        "log": os.path.join(results_dir, f"log_{name}.txt"),
        "metrics": os.path.join(results_dir, f"rollout_{name}.csv"),
        "done": os.path.join(results_dir, f"done_{name}.json"),
    }


def _read_done(path: str, fingerprint: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    with open(path) as stream:
        done = json.load(stream)
    return done if done["fingerprint"] == fingerprint else None


# --------------------------------------------------------------------------
# Worker process: trains and evaluates one model
# --------------------------------------------------------------------------


def protect_worker() -> None:
    """Makes a native crash readable in the log and spares the notebook."""
    # After a native crash, log the C++ stack too: it names the failing function.
    # PyTorch's handler goes first, because faulthandler passes the signal on to it.
    torch._C._set_print_stack_traces_on_fatal_signal(True)
    faulthandler.enable()
    try:
        # If memory runs out, Linux should stop this process, not the notebook
        with open("/proc/self/oom_score_adj", "w") as stream:
            stream.write("500")
    except OSError:
        pass


def run_worker(job_path: str) -> None:
    protect_worker()
    with open(job_path) as stream:
        job = json.load(stream)
    fingerprint = _fingerprint(job)
    config = Config.from_dict(job["config"])
    name = config.model.name
    paths = _paths(config.data.results_dir, name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_global_seeds(config.seed)
    torch.backends.cudnn.benchmark = False
    # Validate on the same domain as the training slices
    val_brats = job["val_brats"] if config.data.ixi_sampling_weight < 1 else []
    val_pool = StaticLoader(config, job["val_ixi"], val_brats)

    def make_loader(dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=config.train.batch_size,
            shuffle=shuffle,
            collate_fn=lambda b: collate_autoregressive(
                b, target_spatial_size=config.data.padded_size
            ),
        )

    val_loader = make_loader(
        SequentialValidationDataset(val_pool, config, slices_per_vol=10), False
    )
    model = ModelBuilder.build(config).to(device)

    with ActiveLoader(config, job["train_ixi"], job["train_brats"]) as pool:
        train_loader = make_loader(
            AutoregressiveSliceDataset(
                pool, config, samples_per_epoch=job["samples_per_epoch"]
            ),
            True,
        )
        trainer = Trainer(
            config,
            model,
            train_loader,
            val_loader,
            device=device,
            disable_pbar=True,
        )
        history = trainer.fit(config.train.epochs, fingerprint=fingerprint)

    best = trainer.load_best()
    print(
        f"Rolling out from epoch {best['epoch']} "
        f"(best Val: {best['val_loss']:.4f})",
        flush=True,
    )
    rows, seconds = _rollout(model, config, job, val_pool, device)
    pd.DataFrame(rows).to_csv(paths["metrics"], index=False)

    epoch_sec = [h["seconds"] for h in history]
    ram = [h["host_ram_gb"] for h in history]
    _write_atomic(
        paths["done"],
        json.dumps(
            {
                "fingerprint": fingerprint,
                "performance": {
                    "Ablation": name,
                    "Mean_Epoch_Sec": float(np.mean(epoch_sec)),
                    "Std_Epoch_Sec": float(np.std(epoch_sec)),
                    "Rollout_Sec_Per_Vol": float(np.mean(seconds)),
                    "Best_Epoch": best["epoch"],
                    "Peak_Host_RAM_GB": max(ram),
                    "RAM_Delta_GB": ram[-1] - ram[0],
                    "Peak_GPU_VRAM_GB": max(h["gpu_vram_gb"] for h in history),
                },
            }
        ),
    )


def _rollout(model, config, job, val_pool, device):
    """Rolls out every evaluation volume and saves it next to its ground truth."""
    reconstructor = VolumeReconstructor(model, config, device=device)
    loaded = {v.path: v for v in val_pool.pool["ixi"]}
    results_dir = config.data.results_dir
    rows, seconds = [], []

    for path in job["eval_files"]:
        vol = loaded.get(path) or VolumeLoader.load(path)
        if vol is None:
            continue
        vol_id = (
            os.path.basename(path).replace(".nii.gz", "").replace(".nii", "")
        )
        center = vol.shape[0] // 2
        start_z = max(config.data.neighborhood, center - job["rollout_span"])
        end_z = min(vol.shape[0], center + job["rollout_span"])

        t_start = time.perf_counter()
        recon = reconstructor.autoregressive_restore(
            vol.t1, start_z, end_z, "forward", disable_pbar=True
        )
        seconds.append(time.perf_counter() - t_start)
        rows.extend(
            calculate_step_metrics(
                vol.t1,
                recon,
                start_z,
                end_z,
                "forward",
                config.model.name,
                vol_id,
            )
        )
        np.save(
            os.path.join(results_dir, f"{config.model.name}_{vol_id}.npy"),
            recon,
        )
        np.save(os.path.join(results_dir, f"gt_{vol_id}.npy"), vol.t1)

    return rows, seconds


# --------------------------------------------------------------------------
# Supervisor: runs in the notebook or script, holds no data and no GPU memory
# --------------------------------------------------------------------------


def _describe_exit(code: int) -> str:
    if code >= 0:
        return f"exit code {code}, see the traceback above"
    name = signal.Signals(-code).name
    hint = {
        "SIGKILL": "usually the system ran out of RAM",
        "SIGSEGV": "native crash, for example in CUDA",
        "SIGABRT": "native crash, for example in CUDA",
        "SIGBUS": "native crash or full shared memory",
    }.get(name, "stopped from outside")
    return f"{name}: {hint}"


def supervise(
    name: str,
    job: dict,
    config: Config,
    gpu: Optional[int],
    active: dict,
    is_done: Callable[[], bool],
    worker: str = "spirec.training.runner",
) -> bool:
    """
    Runs one model to completion, restarting its process after a crash.

    worker names the module whose run_worker(job_path) does the work. If it exits
    with OUT_OF_TIME, no further model is started.
    """
    paths = _paths(config.data.results_dir, name)
    tag = f"[{'CPU' if gpu is None else f'GPU {gpu}'} | {name}]"
    if is_done():
        print(f"{tag} Already finished with these settings, skipped", flush=True)
        return True
    _write_atomic(paths["job"], json.dumps(job))

    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Processes that each use every CPU core slow each other down badly
    n_workers = max(1, torch.cuda.device_count())
    env.setdefault(
        "OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 1) // n_workers))
    )
    if gpu is not None:
        # Respect an existing restriction, such as one set by a cluster scheduler
        visible = env.get("CUDA_VISIBLE_DEVICES")
        env["CUDA_VISIBLE_DEVICES"] = (
            visible.split(",")[gpu].strip() if visible else str(gpu)
        )

    def last_progress() -> int:
        """Time of the last finished epoch."""
        pattern = os.path.join(
            glob.escape(config.data.weights_dir),
            f"{glob.escape(name)}_*last.pt",
        )
        return max((os.stat(p).st_mtime_ns for p in glob.glob(pattern)), default=0)

    crashes = 0
    while True:
        progress = last_progress()
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                WORKER_CODE,
                json.dumps(sys.path),
                paths["job"],
                worker,
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        active[name] = proc
        with open(paths["log"], "a") as log:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                print(f"{tag} {line.rstrip()}", flush=True)
        code = proc.wait()
        if code == 0:
            return True
        if code == OUT_OF_TIME:
            active["out_of_time"] = True
            return False
        if active.get("stopping"):
            return False

        crashes = 1 if last_progress() != progress else crashes + 1
        ram = psutil.virtual_memory()
        message = (
            f"[!] Process died ({_describe_exit(code)}). "
            f"Free host RAM now: {ram.available / 1024**3:.1f} GB"
        )
        with open(paths["log"], "a") as log:
            log.write(message + "\n")
        print(f"{tag} {message}", flush=True)
        if crashes > MAX_RESTARTS:
            print(f"{tag} [!] Giving up on this model", flush=True)
            return False
        print(f"{tag} Restarting from the last finished epoch", flush=True)
        time.sleep(5)


def run_queue(pending: queue.Queue, start: Callable) -> None:
    """
    Works through (name, config) pairs, one process per GPU at a time. A GPU that
    becomes free takes the next pair. start(name, config, gpu, active) runs one.
    """
    active: dict = {}

    def gpu_track(gpu: Optional[int]) -> None:
        while not (active.get("stopping") or active.get("out_of_time")):
            try:
                name, config = pending.get_nowait()
            except queue.Empty:
                return
            start(name, config, gpu, active)

    gpus = list(range(torch.cuda.device_count())) or [None]
    tracks = [
        threading.Thread(target=gpu_track, args=(g,), daemon=True) for g in gpus
    ]
    for track in tracks:
        track.start()
    try:
        for track in tracks:
            track.join()
    finally:
        # Interrupting the cell must not leave processes holding the GPUs
        active["stopping"] = True
        for proc in [p for p in active.values() if p is not True]:
            if proc.poll() is None:
                proc.kill()


def run_experiments(
    experiments: Dict[str, Config],
    train_ixi: List[str],
    train_brats: List[dict],
    val_ixi: List[str],
    val_brats: List[dict],
    eval_files: List[str],
    samples_per_epoch: int,
    rollout_span: int = 20,
) -> List[str]:
    """
    Trains and evaluates every experiment, one process per GPU at a time.

    Experiments start in the given order as GPUs become free, so put the slowest
    first. Calling it again resumes unfinished models and skips finished ones.

    Returns:
        Names of the models that finished. Their results are combined into
        ablation_metrics.csv and training_performance.csv.
    """
    data = next(iter(experiments.values())).data
    os.makedirs(data.results_dir, exist_ok=True)
    os.makedirs(data.weights_dir, exist_ok=True)

    jobs = {}
    pending = queue.Queue()
    for name, config in experiments.items():
        config = copy.deepcopy(config)
        config.model.name = name
        jobs[name] = {
            "config": dataclasses.asdict(config),
            "train_ixi": list(train_ixi),
            "train_brats": list(train_brats),
            "val_ixi": list(val_ixi),
            "val_brats": list(val_brats),
            "eval_files": list(eval_files),
            "samples_per_epoch": samples_per_epoch,
            "rollout_span": rollout_span,
        }
        pending.put((name, config))

    def start(name, config, gpu, active):
        done = _paths(data.results_dir, name)["done"]
        fingerprint = _fingerprint(jobs[name])
        supervise(
            name,
            jobs[name],
            config,
            gpu,
            active,
            is_done=lambda: _read_done(done, fingerprint) is not None,
        )

    run_queue(pending, start)

    finished, metrics, performance = [], [], []
    for name in experiments:
        paths = _paths(data.results_dir, name)
        done = _read_done(paths["done"], _fingerprint(jobs[name]))
        if done:
            finished.append(name)
            metrics.append(pd.read_csv(paths["metrics"]))
            performance.append(done["performance"])

    if finished:
        pd.concat(metrics).to_csv(
            os.path.join(data.results_dir, "ablation_metrics.csv"), index=False
        )
        pd.DataFrame(performance).to_csv(
            os.path.join(data.results_dir, "training_performance.csv"),
            index=False,
        )
    failed = [name for name in experiments if name not in finished]
    if failed:
        print(f"[!] NOT FINISHED: {failed}. Run again to resume.", flush=True)
    return finished
