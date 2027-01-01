import os

import pandas as pd
import pytest
import torch

from spirec.inference.position_norm import NormPredictor
from spirec.training import stage_two, stateful
from spirec.training.sequence_trainer import SequenceTrainer

from test_stateful import model_for, store, tiny_config, volumes  # noqa: F401


def trainer_for(name, store, tmp_path, epochs=2):  # noqa: F811
    model, config = model_for(name)
    config.data.weights_dir = str(tmp_path / "w")
    config.seq.epochs_real = epochs
    names = list(store.volumes)
    return SequenceTrainer(
        config, model, store, names[:16], names[16:20], torch.device("cpu"), "x"
    )


def test_checkpoint_restores_the_averages_of_every_position(
    store, tmp_path  # noqa: F811
):
    trainer = trainer_for("snn_carry", store, tmp_path)
    history = trainer.fit("real")
    other = trainer_for("snn_carry", store, tmp_path)
    other.load("real", "last")
    again = other._validate("real")
    for key in ("val_loss", "val_l1_step1", "val_l1_step4"):
        assert again[key] == pytest.approx(history[-1][key], rel=1e-5)
    tables = other.predict.by_position.values()
    assert all(len(t) == other.cfg.seq.length for t in tables)


def test_resumed_training_equals_training_in_one_go(
    store, tmp_path  # noqa: F811
):
    whole = trainer_for("twin_carry", store, tmp_path / "a", epochs=2)
    whole.fit("real")
    broken = trainer_for("twin_carry", store, tmp_path / "b", epochs=2)
    save = broken._save

    def stop_after_first(stage, kind, state):
        save(stage, kind, state)
        if kind == "last":
            raise KeyboardInterrupt

    broken._save = stop_after_first
    with pytest.raises(KeyboardInterrupt):
        broken.fit("real")
    resumed = trainer_for("twin_carry", store, tmp_path / "b", epochs=2)
    resumed.fit("real")
    for a, b in zip(whole.model.parameters(), resumed.model.parameters()):
        torch.testing.assert_close(a, b)


@torch.no_grad()
def test_a_wiped_state_uses_the_averages_of_the_first_slice():
    for name, expected in (("snn_carry", [1, 2, 1, 1]), ("snn_reset", [1, 2, 3, 4])):
        model, config = model_for(name)
        predictor = NormPredictor(model.eval(), config)
        seen = []
        predictor.run(
            torch.rand(1, 7, 32, 32),
            torch.ones(1, 1, 32, 32),
            wipe_from=2,
            on_step=lambda _: seen.append(predictor.position),
        )
        assert seen == expected


def test_stage_two_end_to_end(volumes, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    old, new = str(tmp_path / "old"), str(tmp_path / "new")
    store_dir = str(tmp_path / "store")
    runs = stateful.make_runs(
        old, ["snn_carry", "vanilla_unet"], [3], [0], tiny_config()
    )
    split = stateful.split_volumes(volumes, old, n_val=1)
    config = next(iter(runs.values()))
    stage_two.build_store(volumes, config.data.padded_size, store_dir)
    os.makedirs(os.path.join(old, "checkpoints"))
    for run in runs.values():
        # An original checkpoint: no averages per position
        for stage in ("real", "own"):
            torch.manual_seed(0)
            torch.save(
                {
                    "fingerprint": stateful.training_fingerprint(run, split, 1),
                    "epoch": 2,
                    "model": stateful.ModelBuilder.build(run).state_dict(),
                },
                SequenceTrainer.path(run, stage, "last"),
            )
    before = sorted(os.listdir(os.path.join(old, "checkpoints")))
    stage_two.run(runs, volumes, old, new, store_dir)
    assert sorted(os.listdir(os.path.join(old, "checkpoints"))) == before
    trained = os.listdir(os.path.join(new, "checkpoints"))
    assert sorted(trained) == [
        "snn_carry_n3_s0_own_best.pt",
        "snn_carry_n3_s0_own_last.pt",
    ]
    metrics = stateful.load_results(new)["metrics"]
    assert set(metrics["stage"]) == {"real", "own"}
    assert set(metrics["checkpoint"]) == {"last"}
    assert set(metrics["model"]) == {"snn_carry", "vanilla_unet"}
    assert pd.notna(metrics["SSIM"]).all()
