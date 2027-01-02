from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from spirec.models.layers.spiking_blocks import (
    SpikingConvUnit,
    SpikingResidualBlock,
    make_neuron,
)


class SpikeARUNet(nn.Module):
    """
    2.5D Spiking Autoregressive U-Net executing under Paradigm B.
    Input:  Context stack C_z in R^(B, N, H, W).
    Decodes via Non-Spiking Analog Leaky Membrane Integration over T_sim steps.

    The hidden membrane potentials are returned in metrics["state"]. Passing them
    to the next call as u_init carries them to the next slice. The readout
    membrane always starts at zero, so the output cannot simply copy the last one.

    adaptation: (starting rho, starting gamma) gives every hidden layer ALIF
    neurons. The rest of the network, and its starting weights, stay the same.
    """

    def __init__(
        self,
        in_channels: int = 3,
        base_filters: int = 32,
        t_sim: int = 4,
        v_threshold: float = 1.0,
        initial_beta: float = 0.8,
        surrogate_alpha: float = 2.0,
        spiking: bool = True,
        predict_change: bool = False,
        adaptation: Optional[Tuple[float, float]] = None,
    ):
        super().__init__()
        # A change can be negative, a slice cannot
        self.squash = torch.tanh if predict_change else torch.sigmoid
        self.t_sim = t_sim
        self.base_filters = base_filters

        # 1. Direct Analog Current Drive
        self.input_encoder = nn.Conv2d(
            in_channels, base_filters, kernel_size=3, padding=1, bias=False
        )
        self.input_bn = nn.BatchNorm2d(base_filters)
        self.input_plif = make_neuron(
            base_filters,
            initial_beta,
            surrogate_alpha,
            spiking,
            adaptation,
            v_threshold,
        )

        # 2. Encoder Pipeline
        self.enc1 = SpikingResidualBlock(
            base_filters,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )
        self.down1 = SpikingConvUnit(
            base_filters,
            base_filters * 2,
            stride=2,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )

        self.enc2 = SpikingResidualBlock(
            base_filters * 2,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )
        self.down2 = SpikingConvUnit(
            base_filters * 2,
            base_filters * 4,
            stride=2,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )

        # 3. Bottleneck
        self.bottleneck = SpikingResidualBlock(
            base_filters * 4,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )

        # 4. Decoder Pipeline
        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = SpikingConvUnit(
            base_filters * 4 + base_filters * 2,
            base_filters * 2,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = SpikingConvUnit(
            base_filters * 2 + base_filters,
            base_filters,
            surrogate_alpha=surrogate_alpha,
            spiking=spiking,
            initial_beta=initial_beta,
            adaptation=adaptation,
        )

        # 5. Non-Spiking Analog Readout
        self.readout_conv = nn.Conv2d(base_filters, 1, kernel_size=3, padding=1)
        self.readout_beta = nn.Parameter(
            torch.tensor([0.7], dtype=torch.float32)
        )

        # Layer tracking references for firing rate statistics
        self.spiking_layers = [
            self.input_plif,
            self.enc1.unit1.plif,
            self.enc1.unit2.plif,
            self.down1.plif,
            self.enc2.unit1.plif,
            self.enc2.unit2.plif,
            self.down2.plif,
            self.bottleneck.unit1.plif,
            self.bottleneck.unit2.plif,
            self.dec2.plif,
            self.dec1.plif,
        ]

    def forward(
        self,
        ctx_stack: torch.Tensor,
        u_init: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        b, _, h, w = ctx_stack.shape
        init = u_init or {}
        state = {}

        # A. Analog Drive Injection
        i_drive = self.input_bn(self.input_encoder(ctx_stack))
        # Replicate input current across micro-time tau in {1, ..., T_sim}
        i_seq = i_drive.unsqueeze(0).repeat(self.t_sim, 1, 1, 1, 1)
        s_in, state["input"] = self.input_plif(i_seq, init.get("input"))

        # B. Encoder Flow
        s_e1, state["enc1"] = self.enc1(s_in, init.get("enc1", (None, None)))
        s_d1, state["down1"] = self.down1(s_e1, init.get("down1"))

        s_e2, state["enc2"] = self.enc2(s_d1, init.get("enc2", (None, None)))
        s_d2, state["down2"] = self.down2(s_e2, init.get("down2"))

        # C. Bottleneck Flow
        s_bot, state["bottleneck"] = self.bottleneck(
            s_d2, init.get("bottleneck", (None, None))
        )

        # D. Decoder Flow with Nearest-Neighbor Upsampling
        t = self.t_sim

        # Stage 2 Up
        s_bot_flat = s_bot.reshape(
            t * b, s_bot.shape[2], s_bot.shape[3], s_bot.shape[4]
        )
        up2_flat = self.up2(s_bot_flat)
        up2_seq = up2_flat.reshape(
            t, b, up2_flat.shape[1], up2_flat.shape[2], up2_flat.shape[3]
        )
        s_dec2, state["dec2"] = self.dec2(
            torch.cat([up2_seq, s_e2], dim=2), init.get("dec2")
        )

        # Stage 1 Up
        s_dec2_flat = s_dec2.reshape(
            t * b, s_dec2.shape[2], s_dec2.shape[3], s_dec2.shape[4]
        )
        up1_flat = self.up1(s_dec2_flat)
        up1_seq = up1_flat.reshape(
            t, b, up1_flat.shape[1], up1_flat.shape[2], up1_flat.shape[3]
        )
        s_dec1, state["dec1"] = self.dec1(
            torch.cat([up1_seq, s_e1], dim=2), init.get("dec1")
        )

        # E. Non-Spiking Analog Membrane Voltage Integration
        dec1_flat = s_dec1.reshape(t * b, s_dec1.shape[2], h, w)
        currents = self.readout_conv(dec1_flat).reshape(t, b, 1, h, w)

        u_out = torch.zeros(
            (b, 1, h, w), device=ctx_stack.device, dtype=ctx_stack.dtype
        )
        beta_ro = torch.sigmoid(self.readout_beta)
        accumulated_slices = []

        for tau in range(self.t_sim):
            u_out = beta_ro * u_out + currents[tau]
            accumulated_slices.append(self.squash(u_out))

        x_hat = torch.stack(accumulated_slices, dim=0).mean(dim=0)

        # F. Differentiable Firing Rate Statistics Tracking
        spike_tensors = [s_in, s_e1, s_d1, s_e2, s_d2, s_bot, s_dec2, s_dec1]
        layer_means = [torch.mean(s) for s in spike_tensors]
        mean_spike_rate = torch.stack(layer_means).mean()

        metrics = {
            "mean_spike_rate": mean_spike_rate,
            "synops_ratio": (mean_spike_rate * self.t_sim).detach().item(),
            "state": state,
        }

        return x_hat, metrics
