"""
What a model sees of the earlier slices.

slices:       the last N slices
changes:      the last slice and the N - 1 latest differences between slices
events:       the last slice and the N - 1 latest pairs of ON and OFF maps
events_only:  the ON and OFF maps alone

Events work as in an event camera. Every pixel keeps a reference value. When a
new slice differs from it by at least the threshold, the pixel sends one event
per whole threshold, and the reference moves by exactly that much. What is left
stays in the difference and can trigger an event later.
"""

from typing import List, Tuple

import torch

from spirec.configs.config import Config

INPUTS = ("slices", "changes", "events", "events_only")


def input_channels(config: Config) -> int:
    n = config.data.neighborhood
    kind = config.encoding.inputs
    if kind not in INPUTS:
        raise ValueError(f"Unknown input: {kind}")
    if kind.startswith("events") and n < 2:
        raise ValueError("Events need at least two context slices")
    return {
        "slices": n,
        "changes": n,
        "events": 2 * n - 1,
        "events_only": 2 * n - 2,
    }[kind]


def encode_step(
    reference: torch.Tensor, new: torch.Tensor, threshold: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Signed number of events of each pixel, and the moved reference."""
    # The small term keeps a change of exactly one threshold from being missed
    change = (new.float() - reference) / threshold
    count = torch.trunc(change + 1e-4 * change.sign())
    return count, reference + count * threshold


class SliceEncoder:
    """Builds the input of each prediction while a sequence grows."""

    def __init__(self, config: Config):
        self.kind = config.encoding.inputs
        self.threshold = config.encoding.threshold
        self.n_ctx = config.data.neighborhood
        self.sends_events = self.kind.startswith("events")
        self.density = None  # Share of tissue pixels with an event, last slice

    def start(self, history: List[torch.Tensor]) -> None:
        """history: the first real slices, (B, 1, H, W) each."""
        self.maps: List[torch.Tensor] = []
        self.density = None
        self.reference = history[0].float()
        for new in history[1:]:
            self.push(new)

    def push(self, new: torch.Tensor) -> None:
        """Takes the slice that was just added to the history."""
        if not self.sends_events:
            return
        count, self.reference = encode_step(
            self.reference, new, self.threshold
        )
        self.maps.append(torch.cat([count.clamp(min=0), -count.clamp(max=0)], 1))
        self.maps = self.maps[-(self.n_ctx - 1) :]
        tissue = (new > 0.01).float()
        self.density = ((count != 0) * tissue).sum() / tissue.sum().clamp(min=1)

    def context(self, history: List[torch.Tensor]) -> torch.Tensor:
        """Input channels, oldest information first."""
        last = history[-self.n_ctx :]
        if self.kind == "slices":
            return torch.cat(last, dim=1)
        if self.kind == "changes":
            steps = [b - a for a, b in zip(last, last[1:])]
            return torch.cat([*steps, last[-1]], dim=1)
        if self.kind == "events":
            return torch.cat([*self.maps, last[-1]], dim=1)
        return torch.cat(self.maps, dim=1)
