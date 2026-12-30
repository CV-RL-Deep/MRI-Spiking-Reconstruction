import copy

import torch

from spirec.configs.config import Config
from spirec.models import ModelBuilder
from spirec.training.trainer import Trainer


def test_recalibration_matches_data_and_keeps_weights(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.model.architecture = "spike_unet"
    config.model.base_filters = 4
    config.train.bn_calibration_batches = 2
    torch.manual_seed(0)
    batches = [{"ctx_stack": torch.rand(4, 3, 16, 16)} for _ in range(3)]
    model = ModelBuilder.build(config)
    trainer = Trainer(config, model, batches, device=torch.device("cpu"))

    model.input_bn.running_mean.fill_(100.0)  # Stale average
    weights = copy.deepcopy(dict(model.named_parameters()))
    trainer.recalibrate_batchnorm()

    with torch.no_grad():
        drive = [model.input_encoder(b["ctx_stack"]) for b in batches[:2]]
    expected = torch.stack([d.mean(dim=(0, 2, 3)) for d in drive]).mean(0)
    torch.testing.assert_close(model.input_bn.running_mean, expected)
    assert model.input_bn.momentum == 0.1
    for name, value in model.named_parameters():
        torch.testing.assert_close(value, weights[name])
