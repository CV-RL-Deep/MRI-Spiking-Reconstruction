import pandas as pd
import pytest
import torch

from spirec.evaluation import drift, scaling
from spirec.training import stateful
from spirec.training.sequence_trainer import SequenceTrainer

from test_stateful import (  # noqa: F401
    model_for,
    session,
    store,
    tiny_config,
    volumes,
)


@pytest.mark.parametrize("name", list(stateful.SCALE_MODELS))
def test_settings_reach_the_model(name):
    model, config = model_for(name)
    steps4 = name.endswith("steps4")
    assert model.t_sim == (4 if steps4 else 2)
    assert model.base_filters == (4 if steps4 else 7)
    assert config.snn.spiking == name.startswith("snn")
    assert config.snn.stateful_across_slices
    assert len(model.spiking_layers) == 11
    # Every layer, not only the first, keeps 64% of its potential per slice
    for layer in model.spiking_layers:
        kept = torch.sigmoid(layer.w_beta) ** model.t_sim
        torch.testing.assert_close(kept, torch.full_like(kept, 0.64))


def test_wide_model_has_the_size_of_the_dense_one():
    from spirec.configs.config import Config

    sizes = [
        sum(p.numel() for p in model_for(n, Config())[0].parameters())
        for n in ("snn_wide", "twin_wide", "vanilla_unet")
    ]
    assert sizes[0] == sizes[1]
    assert abs(sizes[0] / sizes[2] - 1) < 0.05


@pytest.mark.parametrize("stage", ["real", "own"])
def test_recomputing_changes_neither_loss_nor_gradients(
    store, tmp_path, stage  # noqa: F811
):
    grads = []
    for n in (0, 3):
        model, config = model_for("snn_steps4")
        config.data.weights_dir = str(tmp_path)
        config.snn.recompute_slices = n
        names = list(store.volumes)
        trainer = SequenceTrainer(
            config, model, store, names[:20], names[20:], torch.device("cpu")
        )
        model.train()
        calls = []
        handle = model.input_plif.register_forward_hook(
            lambda *_: calls.append(1)
        )
        slices = torch.rand(
            2, 7, 32, 32, generator=torch.Generator().manual_seed(1)
        )
        preds = trainer._forward_train(slices, torch.ones(2, 1, 32, 32), stage)
        loss, _ = trainer._loss(preds, slices)
        loss.backward()
        handle.remove()
        assert len(calls) == 4 + n
        assert trainer.predict.model is model
        grads.append([loss.detach(), *(p.grad for p in model.parameters())])
    assert any(g.abs().sum() > 0 for g in grads[0][1:])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)


def test_recomputing_and_new_settings_keep_old_runs_valid():
    split = {"train": ["a"], "val": ["b"]}
    marks = {}
    for name in ("snn_carry", "snn_steps4", "snn_wide"):
        _, config = model_for(name)
        marks[name] = stateful.training_fingerprint(config, split)
        config.snn.recompute_slices = 7
        assert stateful.training_fingerprint(config, split) == marks[name]
    assert len(set(marks.values())) == 3


def fake_check(root, gb, seconds):
    (root / "checkpoints").mkdir(parents=True)
    epoch = dict(
        gpu_gb=gb, train_seconds=seconds, epoch_seconds=seconds + 10, sequences=160
    )
    for model in stateful.SCALE_MODELS:
        for stage in ("real", "own"):
            torch.save(
                {"history": [epoch] * 2, "epoch": 2},
                root / "checkpoints" / f"{model}_n3_s0_{stage}_last.pt",
            )


@pytest.mark.parametrize(
    "gb,seconds,ok", [(12, 50, True), (14.2, 50, False), (12, 100, False)]
)
def test_check_stops_if_memory_or_hours_run_out(tmp_path, gb, seconds, ok):
    fake_check(tmp_path / "check", gb, seconds)
    runs = stateful.make_runs(
        "x", list(stateful.SCALE_MODELS), [3], [0, 1, 2]
    )
    passed, table, text = scaling.check_report(
        str(tmp_path / "check"), runs, 2, str(tmp_path / "empty")
    )
    assert passed == ok, text
    assert ("STOP" in text) != ok
    # 42 epochs of 4 * seconds + 10
    assert table.loc["snn_wide", "gpu_hours_per_run"] == pytest.approx(
        42 * (4 * seconds + 10) / 3600
    )
    assert len(table) == 4


def test_check_stops_if_a_model_gave_no_result(tmp_path):
    runs = stateful.make_runs("x", ["snn_wide"], [3], [0])
    ok, _, text = scaling.check_report(str(tmp_path), runs, 2, str(tmp_path))
    assert not ok and "snn_wide" in text


def fake_results(level):
    rows = []
    models = ["snn_carry", "twin_carry", "vanilla_unet", *stateful.SCALE_MODELS]
    for model in models:
        for seed in range(3):
            for context in ("real", "rollout"):
                for v, volume in enumerate("abcd"):
                    for k in range(1, 13):
                        ssim = (0.9 if context == "real" else level(model)) + v / 1e3
                        rows.append((model, seed, context, volume, k, ssim, 0.1))
    table = pd.DataFrame(
        rows, columns=["model", "seed", "context", "volume", "k", "SSIM", "MAE"]
    )
    return table.assign(n_ctx=3, stage="real", checkpoint="last")


def test_verdicts_contrasts_and_figure(tmp_path):
    level = {"snn_wide": 0.5, "twin_wide": 0.4, "snn_steps4": 0.3}
    metrics = fake_results(lambda m: level.get(m, 0.4))
    table = drift.contrast_table(
        drift.volume_table(metrics), n_boot=200, contrasts=scaling.CONTRASTS
    )
    assert set(table["contrast"]) == set(scaling.CONTRASTS)
    out = scaling.verdicts(table, 10, "real")
    assert out["Larger network"] == "Hypothesis supported"
    assert "not supported" in out["4 steps"]
    gap = table[
        (table.contrast == "Change of the gap, larger network (interaction)")
        & (table.measure == "drift")
        & (table.horizon == 10)
    ]
    assert gap["effect"].item() == pytest.approx(-0.1)
    floor = pd.DataFrame(
        {"context": "rollout", "k": range(1, 13), "SSIM": 0.3}
    )
    scaling.figure(metrics, floor, str(tmp_path))
    assert (tmp_path / "scaling_rollouts.png").exists()
    few = table[~table.contrast.eq(scaling.SPIKES["steps4"])]
    assert "missing" in scaling.verdicts(few, 10, "real")["4 steps"]


def test_scaled_model_trains_and_is_scored(session):  # noqa: F811
    _, done = session(
        models=("snn_steps4",), checkpoints=("last",), own_start="last"
    )
    assert done == ["snn_steps4_n3_s0"]
