import numpy as np
import pandas as pd
import pytest
import torch

from spirec.evaluation import norm_check
from spirec.inference.sequence import SlicePredictor

from test_stateful import model_for


def make(name="snn_carry"):
    model, config = model_for(name)
    slices = torch.rand(4, 3 + 5, 32, 32)
    inside = torch.ones(4, 1, 32, 32)
    # Give the saved averages values of their own
    model.train()
    with torch.no_grad():
        SlicePredictor(model, config).run(slices, inside)
    model.eval()
    return model, config, slices, inside


@pytest.mark.parametrize("name", ["snn_carry", "twin_reset", "vanilla_unet"])
@torch.no_grad()
def test_statistics_are_exchanged_and_restored(name):
    model, config, slices, inside = make(name)
    plain = SlicePredictor(model, config).run(slices, inside)
    model.train()
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    in_training = SlicePredictor(model, config).run(slices, inside)
    model.load_state_dict(saved)
    model.eval()

    predictor = norm_check.NormPredictor(model, config)
    torch.testing.assert_close(predictor.run(slices, inside), plain)
    predictor.use("batch")
    torch.testing.assert_close(predictor.run(slices, inside), in_training)
    predictor.calibrate([(slices, inside)], amp=False)
    torch.testing.assert_close(predictor.run(slices, inside), plain)
    for key, value in model.state_dict().items():
        if "num_batches" not in key:
            torch.testing.assert_close(value, saved[key])


@torch.no_grad()
def test_positions_reproduce_the_batch_they_were_measured_on():
    # The smooth twin: in the SNN a tiny difference can flip a spike
    model, config, slices, inside = make("twin_carry")
    predictor = norm_check.NormPredictor(model, config)
    predictor.calibrate([(slices, inside)], amp=False)
    predictor.use("batch")
    batch = predictor.run(slices, inside)
    predictor.use("position")
    # Equal up to the n / (n - 1) of the unbiased variance
    first = predictor.run(slices, inside)
    torch.testing.assert_close(first, batch, atol=1e-2, rtol=1e-2)
    # The position starts again with every sequence, and stays at the last one
    torch.testing.assert_close(predictor.run(slices, inside), first)
    predictor.run(torch.cat([slices, slices], 1), inside)


def fake_errors(shared, position, data_gap=0.0, reset_shared=0.0):
    rows = []
    for model, extra, fixed in (
        ("snn_carry", shared, position),
        ("twin_carry", shared, position),
        ("snn_reset", reset_shared, reset_shared),
        ("twin_reset", reset_shared, reset_shared),
    ):
        for seed in range(3):
            for data in ("train", "val"):
                base = 0.01 + (data_gap if data == "val" else 0)
                for norm, add in (
                    ("batch", 0.0),
                    ("shared", extra),
                    ("position", fixed),
                ):
                    rows.append(
                        dict(
                            checkpoint="last",
                            model=model,
                            seed=seed,
                            data=data,
                            norm=norm,
                            step=1,
                            L1=base + add + 1e-5 * seed,
                        )
                    )
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    "settings, confirmed, fixed",
    [
        (dict(shared=0.01, position=0.001), True, True),
        (dict(shared=0.01, position=0.008), True, False),
        (dict(shared=0.01, position=0.001, data_gap=0.02), False, False),
        (dict(shared=0.01, position=0.001, reset_shared=0.02), False, False),
        (dict(shared=-0.001, position=0.0), False, False),
        (dict(shared=0.0005, position=0.0), False, False),
    ],
)
def test_conclusion(settings, confirmed, fixed):
    out = norm_check.conclusion(norm_check.gap_table(fake_errors(**settings)))
    assert set(out) == {"snn_carry", "twin_carry"}
    for result in out.values():
        assert (result["confirmed"], result["fixed"]) == (confirmed, fixed)
        assert result["seeds"] == 3
    assert np.isfinite(norm_check.gap_table(fake_errors(0.01, 0))["from_norm"]).all()
