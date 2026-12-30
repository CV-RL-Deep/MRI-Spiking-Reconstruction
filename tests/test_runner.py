import dataclasses
import os
import signal
import subprocess
import sys
import threading
import time

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from spirec.configs.config import Config
from spirec.training import runner

EPOCHS = 4


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    """Tiny dataset and settings, small enough for a CPU."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 0)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(6):
        data = np.zeros((40, 40, 30), dtype=np.float32)
        data[4:36, 4:36, 3:27] = rng.uniform(0.2, 1, (32, 32, 24))
        paths.append(str(tmp_path / f"wm{i}.nii"))
        nib.save(nib.Nifti1Image(data, np.eye(4)), paths[-1])

    config = Config()
    config.model.architecture = "vanilla_unet"
    config.model.base_filters = 4
    config.data.padded_size = (32, 32)
    config.data.ixi_cache_size = 4
    config.train.epochs = EPOCHS
    config.train.batch_size = 2
    return config, dict(
        train_ixi=paths[:4],
        train_brats=[],
        val_ixi=paths[4:],
        val_brats=[],
        eval_files=paths[4:],
        samples_per_epoch=8,
        rollout_span=3,
    )


def kill_worker_after_epoch(log_path, epoch, signal_name="KILL"):
    def watch():
        while True:
            time.sleep(0.01)
            if not os.path.exists(log_path):
                continue
            with open(log_path) as stream:
                if f"Ep {epoch:02d}/" in stream.read():
                    subprocess.run(
                        ["pkill", f"-{signal_name}", "-f", "job_killed.json"]
                    )
                    return

    threading.Thread(target=watch, daemon=True).start()


def test_killed_model_resumes_and_others_survive(experiment, capfd):
    config, data = experiment
    results = config.data.results_dir
    kill_worker_after_epoch(os.path.join(results, "log_killed.txt"), 2)

    models = {"killed": config, "other": config}
    assert runner.run_experiments(models, **data) == ["killed", "other"]

    out = capfd.readouterr().out
    assert "SIGKILL: usually the system ran out of RAM" in out
    assert "Resuming after epoch" in out
    log = open(os.path.join(results, "log_killed.txt")).read()
    assert log.count("Ep 01/") == 1  # Finished epochs are not repeated
    assert log.count(f"Ep {EPOCHS:02d}/") == 1
    metrics = pd.read_csv(os.path.join(results, "ablation_metrics.csv"))
    assert metrics.groupby("Ablation").size().to_dict() == {
        "killed": 12,
        "other": 12,
    }

    # A second call has nothing left to do
    assert runner.run_experiments(models, **data) == ["killed", "other"]
    assert capfd.readouterr().out.count("Already finished") == 2


def test_native_crash_logs_both_stacks_and_resumes(experiment):
    config, data = experiment
    log_path = os.path.join(config.data.results_dir, "log_killed.txt")
    kill_worker_after_epoch(log_path, 2, "SEGV")

    assert runner.run_experiments({"killed": config}, **data) == ["killed"]
    log = open(log_path).read()
    assert "Fatal Python error: Segmentation fault" in log
    assert "FatalSignalHandler" in log  # C++ stack from PyTorch
    assert "Resuming after epoch" in log


def test_broken_model_does_not_stop_the_others(experiment, monkeypatch, capfd):
    config, data = experiment
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    broken = Config.from_dict(dataclasses.asdict(config))
    broken.model.architecture = "no_such_model"

    models = {"broken": broken, "good": config}
    assert runner.run_experiments(models, **data) == ["good"]
    out = capfd.readouterr().out
    assert "Traceback" in out
    assert "NOT FINISHED: ['broken']" in out


def test_outdated_backport_next_to_the_package(experiment, monkeypatch):
    """Kaggle has a broken pathlib.py in the folder spirec is installed in."""
    config, data = experiment
    site = os.path.abspath("site-packages")
    os.mkdir(site)
    os.symlink(runner.PACKAGE_ROOT, os.path.join(site, "spirec"))
    with open(os.path.join(site, "pathlib.py"), "w") as stream:
        stream.write("from collections import Sequence")
    monkeypatch.setattr(sys, "path", [*sys.path, site])
    monkeypatch.setattr(
        runner, "PACKAGE_ROOT", type(runner.PACKAGE_ROOT)(site, "spirec")
    )
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    config.train.epochs = 1

    assert runner.run_experiments({"model": config}, **data) == ["model"]


def test_signal_names():
    assert "out of RAM" in runner._describe_exit(-signal.SIGKILL)
    assert "CUDA" in runner._describe_exit(-signal.SIGSEGV)
