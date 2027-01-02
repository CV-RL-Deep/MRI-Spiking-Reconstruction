import torch.nn as nn

from spirec.configs.config import Config
from spirec.inference.encoding import input_channels
from spirec.models.dense_unet import DenseUNet2p5D
from spirec.models.losses import (
    CompositeLoss,
    FocalFrequencyLoss,
    GradientSharpnessLoss,
    SharedLoss,
    SpectralLoss,
)
from spirec.models.alif_unet import SpikeALIFARUNet
from spirec.models.spike_unet import SpikeARUNet


class ModelBuilder:
    """Factory to instantiate dense or spiking 2.5D autoregressive architectures."""

    @staticmethod
    def build(config: Config) -> nn.Module:
        arch = config.model.architecture.lower()

        if arch == "vanilla_unet":
            return DenseUNet2p5D(
                in_channels=input_channels(config),
                out_channels=1,
                base_filters=config.model.base_filters,
                predict_change=config.encoding.predict_change,
            )
        elif arch == "baseline_unet":
            # Context slices N + 1 target mask channel
            return DenseUNet2p5D(
                in_channels=input_channels(config) + 1,
                out_channels=1,
                base_filters=config.model.base_filters,
                predict_change=config.encoding.predict_change,
            )
        elif arch == "spike_unet":
            return SpikeARUNet(
                in_channels=input_channels(config),
                base_filters=config.model.base_filters,
                t_sim=config.snn.t_sim,
                v_threshold=config.snn.v_threshold,
                initial_beta=config.snn.initial_beta,
                surrogate_alpha=config.snn.surrogate_alpha,
                spiking=config.snn.spiking,
                predict_change=config.encoding.predict_change,
                adaptation=(config.snn.initial_rho, config.snn.initial_gamma)
                if config.snn.adaptive
                else None,
            )
        elif arch == "spike_alif_unet":
            return SpikeALIFARUNet(
                in_channels=config.data.neighborhood,
                base_filters=config.model.base_filters,
                t_sim=config.snn.t_sim,
                v_0=config.snn.v_threshold,
                initial_beta=config.snn.initial_beta,
                initial_rho=config.snn.initial_rho,
                initial_gamma=config.snn.initial_gamma,
                surrogate_alpha=config.snn.surrogate_alpha,
            )
        else:
            raise ValueError(f"Unsupported architecture: {arch}")


__all__ = [
    "ModelBuilder",
    "DenseUNet2p5D",
    "SpikeARUNet",
    "SpikeALIFARUNet",
    "CompositeLoss",
    "SharedLoss",
    "GradientSharpnessLoss",
    "SpectralLoss",
    "FocalFrequencyLoss",
]
