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
