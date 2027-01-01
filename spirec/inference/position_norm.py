"""
BatchNorm for models that carry state.

In training every slice is normalised with the statistics of its own batch. One
saved average for all slices does not fit a carry model at inference: its state
fills up from empty, so its first slices have other statistics than later ones.
Here every slice position since the state was empty has an average of its own.
Later slices than a training sequence has use that of its last one.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from spirec.configs.config import Config
from spirec.inference.sequence import SlicePredictor

NORMS = ("shared", "batch", "position")


class NormPredictor(SlicePredictor):
    """A SlicePredictor whose BatchNorm statistics can be exchanged."""

    by_position: Dict[str, torch.Tensor]

    def __init__(self, model: nn.Module, config: Config):
        super().__init__(model, config)
        self.norms = {
            n: m
            for n, m in model.named_modules()
            if isinstance(m, nn.BatchNorm2d)
        }
        self.norm = "shared"
        self.position = 0
        self.remember()
        self.by_position = {}

    def remember(self) -> None:
        """Takes the statistics now in the model as the shared ones."""
        self.shared = {
            n: (m.running_mean.clone(), m.running_var.clone())
            for n, m in self.norms.items()
        }

    def use(self, norm: str) -> None:
        if norm not in NORMS:
            raise ValueError(f"Unknown normalisation: {norm}")
        if norm == "position" and not self.by_position:
            raise RuntimeError("Call calibrate first")
        self.norm = norm
        for name, m in self.norms.items():
            # Without saved statistics PyTorch uses those of the batch
            mean, var = (None, None) if norm == "batch" else self.shared[name]
            m.running_mean = None if mean is None else mean.clone()
            m.running_var = None if var is None else var.clone()

    def run(self, *args, **kwargs) -> torch.Tensor:
        self.position = 0
        return super().run(*args, **kwargs)

    def __call__(self, ctx, target, state):
        if self.carry and state is None:
            self.position = 0  # Also when the state is wiped during a rollout
        if self.norm == "position":
            for name, m in self.norms.items():
                table = self.by_position[name]
                row = table[min(self.position, len(table) - 1)]
                m.running_mean.copy_(row[0])
                m.running_var.copy_(row[1])
        self.position += 1
        return super().__call__(ctx, target, state)

    @torch.no_grad()
    def calibrate(
        self, batches, amp: bool, own_from: Optional[int] = None
    ) -> None:
        """Averages the statistics of each position over batches of sequences."""
        self.use("shared")
        sums: Dict[str, dict] = {n: {} for n in self.norms}
        momenta = {n: m.momentum for n, m in self.norms.items()}
        for m in self.norms.values():
            m.momentum = 1.0  # The buffers then hold the last batch alone
        self.model.train()

        def collect(step: int) -> None:
            for name, m in self.norms.items():
                now = torch.stack([m.running_mean, m.running_var])
                sums[name][step] = sums[name].get(step, 0) + now

        count = 0
        for slices, inside in batches:
            with torch.autocast(slices.device.type, enabled=amp):
                self.run(slices, inside, own_from, on_step=collect)
            count += 1
        self.model.eval()
        for name, m in self.norms.items():
            m.momentum = momenta[name]
        self.by_position = {
            n: torch.stack([s[t] for t in sorted(s)]) / count
            for n, s in sums.items()
        }
        self.use("shared")
