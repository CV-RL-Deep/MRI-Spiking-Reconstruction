from typing import Callable, List, Optional

import torch
import torch.nn as nn

from spirec.configs.config import Config
from spirec.inference.encoding import SliceEncoder


class SlicePredictor:
    """Predicts one slice with any model, hiding masks and carried state."""

    def __init__(self, model: nn.Module, config: Config):
        self.model = model
        arch = config.model.architecture
        self.masked = arch == "baseline_unet"
        self.spiking_api = arch == "spike_unet"
        self.carry = self.spiking_api and config.snn.stateful_across_slices
        self.n_ctx = config.data.neighborhood
        self.max_ctx = config.seq.max_context
        self.encoder = SliceEncoder(config)
        self.predict_change = config.encoding.predict_change

    def __call__(self, ctx: torch.Tensor, target: torch.Tensor, state):
        """
        ctx: (B, C, H, W) from the encoder. target: (B, 1, H, W), read by the masked baseline only,
        which gets the outline of the brain in it.
        """
        if self.masked:
            ctx = torch.cat([ctx, (target > 0.01).to(ctx.dtype)], dim=1)
        if not self.spiking_api:
            return self.model(ctx).float(), None
        pred, metrics = self.model(ctx, state if self.carry else None)
        return pred.float(), metrics["state"] if self.carry else None

    def run(
        self,
        slices: torch.Tensor,
        inside: torch.Tensor,
        own_from: Optional[int] = None,
        wipe_from: Optional[int] = None,
        on_step: Optional[Callable[[int], None]] = None,
    ) -> torch.Tensor:
        """
        Predicts slices[:, max_context:] in order, starting from an empty state.

        Args:
            slices: (B, max_context + L, H, W) real slices.
            inside: (B, 1, H, W), zero on the letterbox border.
            own_from: Predictions from this number on (from 0) see the model's
                own earlier output. None: the context is always real.
            wipe_from: From this prediction on, the state is emptied every time.
            on_step: Called after each prediction.
        Returns:
            (B, L, H, W) predictions.
        """
        history: List[torch.Tensor] = [
            slices[:, i : i + 1] for i in range(self.max_ctx)
        ]
        self.encoder.start(history)
        state, preds = None, []
        for t in range(slices.shape[1] - self.max_ctx):
            target = slices[:, self.max_ctx + t][:, None]
            if wipe_from is not None and t >= wipe_from:
                state = None
            ctx = self.encoder.context(history)
            pred, state = self(ctx, target, state)
            if self.predict_change:
                pred = history[-1] + pred
            preds.append(pred)
            if own_from is not None and t >= own_from - 1:
                # As in the rollouts. Gradients do not pass through the feedback
                history.append(pred.detach().clamp(0, 1) * inside)
            else:
                history.append(target)
            if on_step is not None:
                on_step(t)
            self.encoder.push(history[-1])
        return torch.cat(preds, dim=1)
