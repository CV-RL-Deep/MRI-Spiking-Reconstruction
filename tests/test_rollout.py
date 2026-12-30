import copy

import numpy as np
import pytest
import torch

from spirec.configs.config import CFG
from spirec.core.geometry import GeometryOps
from spirec.inference.rollout import VolumeReconstructor

SHAPE = (12, 113, 97)  # (Z, H, W), letterboxed to 160x160


class CopyLast(torch.nn.Module):
    """Perfect model for a static volume. Records the context it receives."""

    def __init__(self, border: float = 0.0):
        super().__init__()
        self.border = border
        self.seen = []

    def forward(self, x):
        self.seen.append(x.clone())
        out = x[:, 2:3].clone()
        out[..., :5] = self.border  # Left letterbox border
        return out


def make_reconstructor(model, arch="vanilla_unet"):
    cfg = copy.deepcopy(CFG)
    cfg.model.architecture = arch
    return VolumeReconstructor(model, cfg, device=torch.device("cpu"))


def textured_volume(static: bool) -> np.ndarray:
    rng = np.random.default_rng(0)
    vol = rng.random(SHAPE, dtype=np.float32)
    return np.repeat(vol[:1], SHAPE[0], axis=0) if static else vol


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_resampling_error_does_not_accumulate(direction):
    vol = textured_volume(static=True)
    out = make_reconstructor(CopyLast()).autoregressive_restore(
        vol, 4, 9, direction, disable_pbar=True
    )
    for z in range(5, 9):
        np.testing.assert_array_equal(out[z], out[4])
    np.testing.assert_array_equal(out[:4], vol[:4])
    np.testing.assert_array_equal(out[9:], vol[9:])


def test_context_order_and_zero_borders():
    vol = textured_volume(static=False)
    for direction, order in (("forward", [1, 2, 3]), ("backward", [11, 10, 9])):
        model = CopyLast(border=1.0)
        make_reconstructor(model).autoregressive_restore(
            vol, 4, 9, direction, disable_pbar=True
        )
        expected, _, _ = GeometryOps.resize_and_pad(
            torch.from_numpy(vol[order]), (160, 160)
        )
        torch.testing.assert_close(model.seen[0][0], expected)
        assert all((x[..., :5] == 0).all() for x in model.seen)


def test_inpainting_feeds_back_no_predictions():
    vol = textured_volume(static=False)
    mask = np.zeros(SHAPE, dtype=np.float32)
    mask[:, 40:60, 40:60] = 1.0
    model = CopyLast()
    out = make_reconstructor(model).autoregressive_restore(
        vol, 4, 9, mask_volume=mask, disable_pbar=True
    )
    np.testing.assert_array_equal(out[mask == 0], vol[mask == 0])
    expected, _, _ = GeometryOps.resize_and_pad(
        torch.from_numpy((vol * (1 - mask))[5:8]), (160, 160)
    )
    torch.testing.assert_close(model.seen[-1][0], expected)


def test_baseline_receives_target_mask():
    vol = textured_volume(static=False)
    vol[:, :, :30] = 0.0
    model = CopyLast()
    make_reconstructor(model, "baseline_unet").autoregressive_restore(
        vol, 4, 6, disable_pbar=True
    )
    expected, _, _ = GeometryOps.resize_and_pad(
        torch.from_numpy((vol[5:6] > 0.01).astype(np.float32)),
        (160, 160),
        mode="nearest",
    )
    torch.testing.assert_close(model.seen[1][0, 3:], expected)
