import pandas as pd
import pytest
import torch

from spirec.configs.config import Config
from spirec.evaluation import adaptive, drift
from spirec.models.layers.alif import CarriedALIF
from spirec.models.layers.plif import PLIF
from spirec.training import stateful

from test_scaling import fake_results
from test_stateful import (  # noqa: F401
    model_for,
    session,
    store,
    volumes,
)

PAIRS = [("snn_alif", "snn_carry"), ("twin_alif", "twin_carry")]


@pytest.mark.parametrize("name,plain", PAIRS)
def test_only_the_neuron_differs_from_the_reference(name, plain):
    model, config = model_for(name)
    other, reference = model_for(plain)
    assert len(model.spiking_layers) == 11
    for layer in model.spiking_layers:
        assert isinstance(layer, CarriedALIF)
        torch.testing.assert_close(
            torch.sigmoid(layer.w_rho), torch.full_like(layer.w_rho, 0.85)
        )
        torch.testing.assert_close(
            torch.nn.functional.softplus(layer.w_gamma),
            torch.full_like(layer.w_gamma, 0.5),
        )
    assert all(isinstance(m, PLIF) for m in other.spiking_layers)
    # Same starting weights for the same seed, plus rho and gamma
    weights, shared = model.state_dict(), other.state_dict()
    for key, value in shared.items():
        assert torch.equal(weights[key], value), key
    extra = set(weights) - set(shared)
    assert {k.rsplit(".", 1)[1] for k in extra} == {"w_rho", "w_gamma"}
    assert config.snn.t_sim == reference.snn.t_sim == 2
    assert config.snn.stateful_across_slices
    assert config.snn.spiking == reference.snn.spiking


@pytest.mark.parametrize("spiking", [True, False])
def test_without_coupling_alif_is_plif(spiking):
    alif = CarriedALIF(3, initial_gamma=1e-6, spiking=spiking)
    plif = PLIF(3, spiking=spiking)
    x = torch.rand(6, 2, 3, 4, 4) * 2
    (a, (u, _)), (b, v) = alif(x), plif(x)
    torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
    torch.testing.assert_close(u, v, atol=1e-4, rtol=0)


def test_threshold_rises_after_spikes_and_falls_back():
    neuron = CarriedALIF(1, initial_beta=0.5, initial_rho=0.5, initial_gamma=1.0)
    drive = torch.full((1, 1, 1, 1, 1), 1.2)
    first, state = neuron(drive)
    assert first.item() == 1 and state[1].item() == 1
    second, state = neuron(drive, state)  # 0.5 * 0.2 + 1.2 = 1.3 is below 2
    assert second.item() == 0 and state[1].item() == pytest.approx(0.5)
    # Without the trace the same membrane would have sent a spike
    assert neuron(drive, (torch.full((1, 1, 1, 1), 0.2), None))[0].item() == 1


@pytest.mark.parametrize("name", ["snn_alif", "twin_alif"])
def test_carried_state_continues_the_same_simulation(name):
    model, _ = model_for(name)
    model.eval()
    x = torch.rand(2, 3, 16, 16) * 3
    outputs = []
    model.dec1.register_forward_hook(lambda _, __, out: outputs.append(out[0]))
    with torch.no_grad():
        model.t_sim = 4
        _, whole = model(x)
        model.t_sim = 2
        _, first = model(x)
        _, second = model(x, first["state"])
    torch.testing.assert_close(outputs[0], torch.cat(outputs[1:]))
    for a, b in zip(whole["state"]["dec1"], second["state"]["dec1"]):
        torch.testing.assert_close(a, b)


def test_every_parameter_gets_a_gradient():
    model, _ = model_for("snn_alif")
    x = torch.rand(2, 3, 32, 32)
    _, first = model(x)
    pred, _ = model(x, first["state"])
    pred.sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


# Computed with the code of feature/snn-scaling (b12531d)
OLD_MARKS = {
    "snn_carry": "151ab4f48b2105c8bb43caf4093bb89fe7dd12c32a96e6e178a652111d37cf65",
    "twin_reset": "e8c45060df159b87725169cab48b416247b0e4434bc70fd38dc17c64e35a2772",
    "snn_steps4": "dbab0837ce1fc99c2c3ee9eeacaed10be2871fa0190cb9aa34f3f1af6f465e95",
    "twin_wide": "ca768812b64a72f00096ca8a7ea77075c5e2b235d1da296ca7c3006105783334",
}


def test_old_runs_stay_valid():
    split = {"train": ["a"], "val": ["b"]}
    for name, mark in OLD_MARKS.items():
        _, config = model_for(name, Config())
        assert stateful.training_fingerprint(config, split) == mark
    _, config = model_for("snn_alif", Config())
    new = stateful.training_fingerprint(config, split)
    assert new not in OLD_MARKS.values()
    config.snn.initial_gamma = 0.25
    assert stateful.training_fingerprint(config, split) != new


def test_verdicts_collapse_and_figure(tmp_path):
    level = {"snn_alif": 0.5, "twin_alif": 0.6}
    metrics = fake_results(lambda m: level.get(m, 0.4))
    frames = [metrics[~metrics.model.str.contains("steps4|wide")]]
    for model in level:
        frames.append(
            metrics[metrics.model == "snn_carry"].assign(
                model=model,
                Brightness_error=-0.2,
                SSIM=lambda t: t.SSIM.where(
                    t.context == "real", t.SSIM - 0.4 + level[model]
                ),
            )
        )
    metrics = pd.concat(frames, ignore_index=True)
    table = drift.contrast_table(
        drift.volume_table(metrics), n_boot=200, contrasts=adaptive.CONTRASTS
    )
    assert set(table["contrast"]) == set(adaptive.CONTRASTS)
    spikes, neuron = adaptive.verdicts(table, 10, "real").values()
    assert spikes.startswith("No") and neuron == "Yes"
    few = table[table.contrast != adaptive.ADAPTATION]
    assert "missing" in list(adaptive.verdicts(few, 10, "real").values())[1]
    collapse = adaptive.collapse_table(metrics)
    assert len(collapse) == 6 and (collapse < 0).all().all()
    floor = pd.DataFrame({"context": "rollout", "k": range(1, 13), "SSIM": 0.3})
    adaptive.figure(metrics, floor, str(tmp_path))
    assert (tmp_path / "alif_rollouts.png").exists()


def test_alif_trains_and_is_scored(session):  # noqa: F811
    _, done = session(
        models=("snn_alif",), checkpoints=("last",), own_start="last"
    )
    assert done == ["snn_alif_n3_s0"]
    tables = stateful.load_results("exp")
    assert tables["metrics"]["Brightness_error"].notna().all()
    assert (tables["activity"]["threshold_rise"] >= 0).all()
    assert any(c.startswith("gamma_") for c in tables["history"].columns)
    assert any(c.startswith("rho_") for c in tables["history"].columns)
