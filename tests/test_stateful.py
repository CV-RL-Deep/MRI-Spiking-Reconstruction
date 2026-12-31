import json
import os
import shutil
import threading
import time

import nibabel as nib
import numpy as np
import pandas as pd
import pytest
import torch

from spirec.configs.config import Config
from spirec.data.slice_store import SliceStore, build_store
from spirec.evaluation import drift
from spirec.inference.sequence import SlicePredictor
from spirec.models import ModelBuilder, SharedLoss
from spirec.models.layers.surrogate import smooth_atan, surrogate_atan
from spirec.models.spike_unet import SpikeARUNet
from spirec.training import stateful


def tiny_config() -> Config:
    config = Config()
    config.model.base_filters = 4
    config.data.padded_size = (32, 32)
    seq = config.seq
    seq.length, seq.batch_size, seq.sequences_per_epoch = 4, 2, 4
    seq.epochs_real, seq.epochs_own, seq.own_from = 2, 1, 2
    seq.val_sequences_per_volume, seq.bn_calibration_batches = 1, 1
    seq.warmup, seq.rollout_steps = 2, 6
    return config


@pytest.fixture
def volumes(tmp_path):
    rng = np.random.default_rng(0)
    paths = []
    for i in range(24):
        data = np.zeros((32, 36, 30), dtype=np.float32)
        data[4:28, 4:32, 3:27] = rng.uniform(0.2, 1, (24, 28, 24))
        paths.append(str(tmp_path / f"wm{i:02d}.nii"))
        nib.save(nib.Nifti1Image(data, np.eye(4)), paths[-1])
    return paths


@pytest.fixture
def store(volumes, tmp_path):
    return SliceStore(build_store(volumes, (32, 32), str(tmp_path / "store")))


def model_for(name: str, config=None, n_ctx: int = 3):
    runs = stateful.make_runs(
        "x", [name], [n_ctx], [0], config or tiny_config()
    )
    config = next(iter(runs.values()))
    torch.manual_seed(0)
    return ModelBuilder.build(config), config


# -- Models -----------------------------------------------------------------


def test_twin_has_the_gradient_of_the_spike():
    x = torch.randn(100, requires_grad=True)
    spike = torch.autograd.grad(surrogate_atan(x).sum(), x)[0]
    smooth = torch.autograd.grad(smooth_atan(x).sum(), x)[0]
    torch.testing.assert_close(spike, smooth)


@pytest.mark.parametrize("spiking", [True, False])
def test_carried_state_continues_the_same_simulation(spiking):
    """Hidden layers: 2 + 2 steps with carried state equal 4 steps in one go."""
    torch.manual_seed(0)
    model = SpikeARUNet(base_filters=4, t_sim=4, spiking=spiking).eval()
    x = torch.rand(2, 3, 16, 16)
    outputs = []
    model.dec1.register_forward_hook(lambda _, __, out: outputs.append(out[0]))
    with torch.no_grad():
        _, whole = model(x)
        model.t_sim = 2
        _, first = model(x)
        _, second = model(x, first["state"])
    torch.testing.assert_close(outputs[0], torch.cat(outputs[1:]))
    torch.testing.assert_close(whole["state"]["dec1"], second["state"]["dec1"])


def test_reset_model_ignores_earlier_slices_and_carry_does_not():
    slices = torch.rand(1, 7, 32, 32)
    changed = slices.clone()
    changed[:, 0] = 0  # Seen by the first prediction only
    inside = torch.ones(1, 1, 32, 32)
    for name, same in (("snn_reset", True), ("snn_carry", False)):
        model, config = model_for(name)
        # Untrained neurons rarely fire. A low threshold makes them react
        for layer in model.spiking_layers:
            layer.v_th = 0.1
        run = SlicePredictor(model.eval(), config).run
        with torch.no_grad():
            a, b = run(slices, inside), run(changed, inside)
        assert not torch.equal(a[:, 0], b[:, 0])
        assert torch.equal(a[:, 1:], b[:, 1:]) == same


def test_paired_models_start_from_the_same_weights():
    states = [model_for(m)[0].state_dict() for m in stateful.STATE_MODELS]
    for other in states[1:]:
        for key, value in states[0].items():
            assert torch.equal(value, other[key])


def test_own_context_starts_when_told():
    class LastSlice(torch.nn.Module):
        def forward(self, ctx):
            return ctx[:, -1:] + 0.1

    config = tiny_config()
    config.model.architecture = "vanilla_unet"
    slices = torch.arange(7.0).view(1, 7, 1, 1).expand(1, 7, 4, 4) / 10
    inside = torch.ones(1, 1, 4, 4)
    inside[..., 0] = 0
    out = SlicePredictor(LastSlice(), config).run(slices, inside, own_from=2)
    # Predictions 0 and 1 follow real slices, 2 and 3 their own output
    torch.testing.assert_close(
        out[0, :, 0, 1], torch.tensor([0.3, 0.4, 0.5, 0.6])
    )
    assert out[0, 3, 0, 0] == pytest.approx(0.1)  # Border was reset to zero


def test_shared_loss_is_zero_for_a_perfect_prediction():
    x = torch.rand(2, 1, 16, 16)
    loss = SharedLoss(Config())
    assert loss(x, x)[0] == 0
    assert loss(x, 1 - x)[0] > 0


# -- Data -------------------------------------------------------------------


def test_plan_is_the_same_for_every_model_and_context(store):
    names = list(store.volumes)
    a, b = tiny_config(), tiny_config()
    b.data.neighborhood = 1
    b.model.architecture = "vanilla_unet"
    p, q = (store.train_plan(names, c, seed=1, epoch=2) for c in (a, b))
    assert p.names == q.names and (p.starts == q.starts).all()
    other = store.train_plan(names, a, seed=1, epoch=3)
    assert other.names != p.names


def test_augmentation_flips_and_rotates_whole_sequences(store):
    config = tiny_config()
    config.aug.prob_rotate = 0
    plan = store.train_plan(list(store.volumes), config, 0, 1)
    plan.flip[:] = [True, False, True, False]
    plan.reverse[:] = [False, True, False, True]
    slices, inside = next(store.batches(plan, config, torch.device("cpu")))
    raw = torch.from_numpy(
        store.read(plan.names[0], plan.starts[0], 7).copy()
    ).float()
    torch.testing.assert_close(slices[0], raw.flip(-1), atol=1e-3, rtol=0)
    raw = torch.from_numpy(
        store.read(plan.names[1], plan.starts[1], 7).copy()
    ).float()
    torch.testing.assert_close(slices[1], raw.flip(0), atol=1e-3, rtol=0)

    # Same direction and centre as a rotation of the image itself
    from scipy.ndimage import rotate

    plan.flip[:], plan.reverse[:], plan.angle[:] = False, False, 3.0
    turned, _ = next(store.batches(plan, config, torch.device("cpu")))
    raw = store.read(plan.names[0], plan.starts[0], 1)[0].astype(np.float32)
    right = rotate(raw, 3.0, reshape=False, order=1)
    wrong = rotate(raw, -3.0, reshape=False, order=1)
    error = [np.abs(turned[0, 0].numpy() - r).mean() for r in (right, wrong)]
    assert min(error) < 0.3 * max(error)


# -- Statistics --------------------------------------------------------------


def fake_metrics(drift_by_model, n_volumes=30, seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    rows = []
    for v in range(n_volumes):
        base = 0.9 + 0.02 * rng.standard_normal()
        for model, d in drift_by_model.items():
            for seed in seeds:
                for k in range(1, 13):
                    noise = 0.01 * rng.standard_normal()
                    for context, value in (
                        ("real", base),
                        ("rollout", base - d + noise),
                    ):
                        rows.append(
                            dict(
                                n_ctx=3,
                                model=model,
                                seed=seed,
                                stage="real",
                                checkpoint="best",
                                context=context,
                                volume=f"v{v}",
                                k=k,
                                SSIM=value,
                                MAE=1 - value,
                            )
                        )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "drifts, expected",
    [
        ((0.10, 0.20, 0.20, 0.20), "Hypothesis supported"),
        ((0.20, 0.10, 0.20, 0.20), "Hypothesis rejected"),
        ((0.10, 0.10, 0.20, 0.20), "Memory reduces drift"),
        ((0.10, 0.20, 0.10, 0.20), "Spikes reduce drift"),
        ((0.20, 0.20, 0.20, 0.20), "No reliable difference"),
        ((0.20, 0.30, 0.20, 0.15), "Hypothesis not supported"),
    ],
)
def test_decision_rule(drifts, expected):
    metrics = fake_metrics(dict(zip(stateful.STATE_MODELS, drifts)))
    table = drift.volume_table(metrics)
    contrasts = drift.contrast_table(table, n_boot=500)
    assert drift.verdict(contrasts, 3, 12).startswith(expected)
    row = contrasts[
        (contrasts["measure"] == "drift")
        & (contrasts["horizon"] == 12)
        & (contrasts["contrast"] == drift.SPIKES_CARRY)
    ].iloc[0]
    assert row["effect"] == pytest.approx(drifts[0] - drifts[1], abs=0.003)
    assert row["n_seeds"] == 3 and row["n_volumes"] == 30


# -- Whole runs --------------------------------------------------------------


@pytest.fixture
def session(volumes, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(
        stateful,
        "split_volumes",
        lambda paths, root, _real=stateful.split_volumes: _real(paths, root, 1),
    )

    def run(root="exp", models=("snn_carry",), seeds=(0,), **kwargs):
        runs = stateful.make_runs(root, models, [3], seeds, tiny_config())
        done = stateful.run_session(
            runs, volumes, root, str(tmp_path / "store"), **kwargs
        )
        return runs, done

    return run


def test_run_stops_in_time_moves_and_continues(session, capfd):
    # No time left: one epoch is finished, then the worker stops by itself
    runs, done = session(hours=0)
    assert done == []
    out = capfd.readouterr().out
    assert "Session time is used up" in out and "Process died" not in out

    # Another account picks the run up from the archive
    stateful.pack("exp", {}, ".")
    shutil.rmtree("exp")
    os.makedirs("input")
    shutil.move("stateful_state_exp.zip", "input")
    assert stateful.restore("exp", "input", "temp") == ["snn_carry_n3_s0"]
    runs, done = session()
    assert done == ["snn_carry_n3_s0"]
    out = capfd.readouterr().out
    assert out.count("[real] Ep 01/") == 0 and out.count("[real] Ep 02/") == 1

    tables = stateful.load_results("exp")
    metrics = tables["metrics"]
    # 2 test volumes, 6 steps, 2 stages, 3 contexts for best and 2 for last
    assert len(metrics) == 2 * 6 * 2 * 5
    first = metrics[(metrics["k"] == 1) & (metrics["checkpoint"] == "best")]
    wide = first.pivot_table(
        index=["stage", "volume"], columns="context", values="SSIM"
    )
    np.testing.assert_allclose(wide["real"], wide["rollout"])  # No drift yet
    assert not np.allclose(
        metrics[(metrics["k"] == 6) & (metrics["context"] == "real")]["SSIM"],
        metrics[(metrics["k"] == 6) & (metrics["context"] == "rollout")][
            "SSIM"
        ],
    )

    # Nothing left to do, and changed settings are refused, not overwritten
    session()
    assert "Already finished" in capfd.readouterr().out
    runs["snn_carry_n3_s0"].train.weight_decay = 1.0
    with pytest.raises(RuntimeError, match="other settings"):
        stateful._refuse_other_settings(
            runs,
            {
                n: stateful.training_fingerprint(
                    c, json.load(open("exp/split.json"))
                )
                for n, c in runs.items()
            },
        )


def test_interrupted_training_gives_the_same_weights(session):
    session(root="whole")
    session(root="parts", hours=0)
    session(root="parts", hours=0)
    session(root="parts")
    a, b = (
        torch.load(f"{r}/checkpoints/snn_carry_n3_s0_own_last.pt")["model"]
        for r in ("whole", "parts")
    )
    for key in a:
        torch.testing.assert_close(a[key], b[key])


def test_crash_resumes(session, capfd):
    def kill():
        log = "exp/results/log_twin_carry_n3_s0.txt"
        while not (os.path.exists(log) and "Ep 01/" in open(log).read()):
            time.sleep(0.01)
        os.system("pkill -KILL -f job_twin_carry_n3_s0.json")

    threading.Thread(target=kill, daemon=True).start()
    _, done = session(models=("twin_carry",))
    assert done == ["twin_carry_n3_s0"]
    assert "Process died (SIGKILL" in capfd.readouterr().out


def test_queue_leaves_no_gpu_idle_longer_than_a_dense_run(tmp_path):
    root = str(tmp_path / "full")
    runs = stateful.make_runs(root, list(stateful.MODELS), [3], [0, 1, 2])
    os.makedirs(os.path.join(root, "checkpoints"))
    for name in stateful.MODELS:
        seconds = 160.0 if name in stateful.STATE_MODELS else 60.0
        epoch = dict(
            epoch_seconds=seconds, train_seconds=seconds, sequences=640
        )
        torch.save(
            {"history": [epoch] * 2, "epoch": 2},
            os.path.join(root, "checkpoints", f"{name}_n3_s0_real_last.pt"),
        )
    plan = stateful.estimate(runs, root, n_gpus=2)
    assert len(plan) == 18
    ends = plan.groupby("gpu")["end"].max()
    dense = 42 * 60 / 3600
    assert ends.max() - ends.min() <= dense
