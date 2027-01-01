import json

import pandas as pd
import pytest
import torch

from spirec.evaluation import drift, slice_events
from spirec.inference.encoding import encode_step
from spirec.inference.sequence import SlicePredictor
from spirec.models import ModelBuilder
from spirec.training import stateful

from test_stateful import model_for, store, tiny_config, volumes  # noqa: F401


def test_events_rebuild_the_slices_to_within_one_threshold():
    slices = torch.rand(12, 20, 20)
    reference = slices[0]
    for new in slices[1:]:
        count, reference = encode_step(reference, new, 0.1)
        assert torch.equal(count, count.round())
        assert (new - reference).abs().max() < 0.1 + 1e-4


def test_small_changes_add_up_to_an_event():
    reference, sent = torch.zeros(1), []
    for value in (0.04, 0.08, 0.12, 0.12):
        count, reference = encode_step(reference, torch.tensor([value]), 0.1)
        sent.append(float(count))
    assert sent == [0, 0, 1, 0]


@pytest.mark.parametrize("name", list(stateful.EVENT_MODELS))
def test_every_variant_trains_and_uses_no_future_slice(name):
    model, config = model_for(name)
    slices, inside = torch.rand(2, 7, 32, 32), torch.ones(2, 1, 32, 32)
    # Batch statistics: without them, an untrained tiny SNN is silent
    SlicePredictor(model.train(), config).run(slices, inside).sum().backward()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0
        for n, p in model.named_parameters()
        if "encoder.weight" in n or "readout_conv" in n
    )
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.track_running_stats, m.running_mean, m.running_var = False, None, None
    predictor = SlicePredictor(model.eval(), config)
    changed = slices.clone()
    changed[:, 5:] = 0
    with torch.no_grad():
        preds = predictor.run(slices, inside)
        other = predictor.run(changed, inside)
    torch.testing.assert_close(preds[:, :3], other[:, :3])  # Targets 3, 4, 5
    assert not torch.allclose(preds[:, 3], other[:, 3])


def test_own_context_makes_the_events_of_the_predictions():
    model, config = model_for("snn_events_slice")
    predictor = SlicePredictor(model.eval(), config)
    slices, seen = torch.rand(1, 7, 32, 32), []
    predictor_call = predictor.__class__.__call__

    class Spy(SlicePredictor):
        def __call__(self, ctx, target, state):
            seen.append(ctx)
            return predictor_call(self, ctx, target, state)

    with torch.no_grad():
        preds = Spy(model, config).run(
            slices, torch.ones(1, 1, 32, 32), own_from=2
        )
    assert seen[0].shape[1] == 5  # Two ON/OFF pairs and the last slice
    reference = slices[:, :1]
    for new in (slices[:, 1:2], slices[:, 2:3], slices[:, 3:4], preds[:, 1:2]):
        count, reference = encode_step(
            reference, new.clamp(0, 1), config.encoding.threshold
        )
    assert torch.equal(seen[2][:, 2:3] - seen[2][:, 3:4], count)
    torch.testing.assert_close(seen[2][:, 4:], preds[:, 1:2])


def test_change_output_starts_from_the_last_slice():
    model, config = model_for("twin_only_change")
    torch.nn.init.zeros_(model.readout_conv.weight)
    torch.nn.init.zeros_(model.readout_conv.bias)
    slices = torch.rand(1, 7, 32, 32)
    with torch.no_grad():
        preds = SlicePredictor(model.eval(), config).run(
            slices, torch.ones(1, 1, 32, 32)
        )
    torch.testing.assert_close(preds, slices[:, 2:6])


def test_dense_model_can_predict_a_change():
    config = tiny_config()
    config.model.architecture = "vanilla_unet"
    config.encoding.predict_change = True
    out = ModelBuilder.build(config)(torch.randn(2, 3, 32, 32))
    assert out.min() < 0


def test_threshold_is_the_largest_good_one_and_is_kept(
    store, tmp_path  # noqa: F811
):
    config, names = tiny_config(), list(store.volumes)
    root = str(tmp_path / "root")
    chosen, table = slice_events.choose_threshold(
        root, store, {"train": names}, config
    )
    good = table[table.ssim_last >= slice_events.TARGET_SSIM].threshold
    assert chosen == (good.max() if len(good) else table.threshold.min())
    again, _ = slice_events.choose_threshold(root, None, {}, config)
    assert again == chosen


def fake_metrics(level):
    rows = []
    for model in stateful.EVENT_MODELS:
        for context in ("real", "rollout"):
            for volume in "ab":
                for k in range(1, 13):
                    ssim = 0.9 if context == "real" else level(model)
                    rows.append((model, context, volume, k, ssim, 0.1))
    table = pd.DataFrame(
        rows, columns=["model", "context", "volume", "k", "SSIM", "MAE"]
    )
    return table.assign(n_ctx=3, seed=0, stage="real", checkpoint="last")


@pytest.mark.parametrize("loss,stop", [(0.02, False), (0.2, True)])
def test_pilot_report_follows_the_plan(loss, stop):
    def level(model):
        value = 0.5 if "slices" in model else 0.5 - loss
        return value + 0.01 * model.endswith("events_change")

    table = slice_events.pilot_table(drift.volume_table(fake_metrics(level)))
    text = slice_events.pilot_report(table)
    assert text.startswith("Best event input: Events, predicting the change")
    assert ("STOP" in text) == stop


def full_metrics(levels):
    """levels: rollout SSIM by model. With real context it is always 0.9."""
    rows = []
    for model, level in levels.items():
        for seed in range(3):
            for i, volume in enumerate("abcd"):
                for k in range(1, 13):
                    noise = 0.001 * (i + seed)
                    rows.append((model, seed, "real", volume, k, 0.9, 0.1))
                    rows.append(
                        (model, seed, "rollout", volume, k, level + noise, 0.2)
                    )
    names = ["model", "seed", "context", "volume", "k", "SSIM", "MAE"]
    return pd.DataFrame(rows, columns=names).assign(
        n_ctx=3, stage="real", checkpoint="last"
    )


@pytest.mark.parametrize(
    "snn,twin,slices,start",
    [
        (0.6, 0.5, 0.4, "Hypothesis supported"),
        (0.5, 0.6, 0.4, "Hypothesis not supported: SNN-events does not drift"),
        (0.6, 0.5, 0.7, "Hypothesis not supported: SNN-events does not drift"),
    ],
)
def test_event_verdict_needs_every_part(snn, twin, slices, start):
    metrics = full_metrics(
        {
            "snn_events_slice": snn,
            "twin_events_slice": twin,
            "snn_carry": slices,
            "twin_carry": 0.5,
        }
    )
    table = drift.contrast_table(
        drift.volume_table(metrics),
        n_boot=200,
        contrasts=slice_events.EVENT_CONTRASTS,
    )
    assert slice_events.event_verdict(table, 10, "real").startswith(start)
    assert slice_events.event_verdict(table, 10, "own").startswith("Not decided")


def test_reference_has_to_use_the_same_split(tmp_path):
    folder = tmp_path / "in" / "corrected_n3"
    (folder / "results").mkdir(parents=True)
    (folder / "split.json").write_text(json.dumps({"test": ["a"]}))
    full_metrics({"snn_carry": 0.4, "snn_reset": 0.3}).to_csv(
        folder / "results" / "metrics_x.csv", index=False
    )
    search = str(tmp_path / "in")
    table = slice_events.reference_metrics(search, "", {"test": ["a"]})
    assert set(table["model"]) == {"snn_carry"}
    with pytest.raises(RuntimeError, match="split"):
        slice_events.reference_metrics(search, "", {"test": ["b"]})
    empty = str(tmp_path / "none")
    assert slice_events.reference_metrics(empty, "", {}) is None


def test_second_stage_can_start_from_the_last_epoch(
    store, tmp_path, monkeypatch  # noqa: F811
):
    """The worker hands the last weights of stage "real" to stage "own"."""
    import dataclasses

    from spirec.training.sequence_trainer import SequenceTrainer

    _, config = model_for("snn_events_slice")
    config.data.weights_dir = str(tmp_path / "w")
    config.data.results_dir = str(tmp_path / "r")
    (tmp_path / "r").mkdir()
    names = list(store.volumes)
    job = {
        "config": dataclasses.asdict(config),
        "split": {"train": names[:16], "val": names[16:20], "test": names[20:]},
        "store": str(tmp_path / "store"),
        "test_paths": {n: str(tmp_path / n) for n in names[20:]},
        "stages": ["real", "own"],
        "checkpoints": ["last"],
        "own_start": "last",
    }
    path = tmp_path / "job.json"
    path.write_text(json.dumps(job))
    starts, fit = {}, SequenceTrainer.fit

    def spy(self, stage, start=None):
        starts[stage] = start
        return fit(self, stage, start)

    monkeypatch.setattr(SequenceTrainer, "fit", spy)
    monkeypatch.setattr(stateful, "protect_worker", lambda: None)
    stateful.run_worker(str(path))
    last = torch.load(
        SequenceTrainer.path(config, "real", "last"), weights_only=True
    )["model"]
    assert starts["real"] is None
    for key, value in last.items():
        torch.testing.assert_close(starts["own"][key], value)
    name = config.model.name
    table = pd.read_csv(tmp_path / "r" / f"metrics_{name}_own.csv")
    assert set(table["checkpoint"]) == {"last"}


def test_activity_of_every_batch_is_filed_under_its_own_step(
    store, volumes  # noqa: F811
):
    """Volumes in several batches give the same table as all in one."""
    import os

    model, config = model_for("snn_events_slice")
    config.seq.warmup, config.seq.rollout_steps = 2, 6
    paths = {os.path.basename(p): p for p in volumes[:4]}
    tables = []
    for size in (4, 2):
        evaluator = drift.DriftEvaluator(
            config, store, paths, torch.device("cpu"), batch_size=size
        )
        predictor = SlicePredictor(model.eval(), config)
        _, table = evaluator.predict(predictor, own_context=False)
        tables.append(table.set_index(["layer", "k"]).sort_index())
    assert tables[1].index.get_level_values("k").max() == 6
    assert tables[0].index.equals(tables[1].index)
    layer = "input_plif"
    pd.testing.assert_series_equal(
        tables[0].loc[layer, "activity"],
        tables[1].loc[layer, "activity"],
        rtol=1e-4,
    )
