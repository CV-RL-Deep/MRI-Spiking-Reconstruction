from collections import deque
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from tqdm import tqdm

from spirec.configs.config import Config
from spirec.core.geometry import GeometryOps


class VolumeReconstructor:
    """
    Execution engine for long-horizon 2.5D autoregressive volume rollouts.
    Supports Dense U-Nets and Paradigm B Spiking Networks.
    """

    def __init__(
        self,
        model: nn.Module,
        config: Config,
        device: Optional[torch.device] = None,
    ):
        self.cfg = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.model.eval()

    def _to_model_grid(
        self, slice_np: np.ndarray, mode: str = "bicubic"
    ) -> Tuple[torch.Tensor, float, torch.Tensor]:
        """Letterboxes a native (H, W) slice to a (1, 1, H_pad, W_pad) tensor."""
        tensor = torch.from_numpy(slice_np)[None, None].to(self.device)
        return GeometryOps.resize_and_pad(
            tensor, self.cfg.data.padded_size, mode=mode
        )

    @torch.no_grad()
    def _predict_padded(
        self, ctx_pad: torch.Tensor, brain_mask_slice: np.ndarray
    ) -> torch.Tensor:
        """
        Executes single slice inference on the model grid.

        Args:
            ctx_pad: (1, N, H_pad, W_pad) letterboxed context.
            brain_mask_slice: (H_orig, W_orig) target mask, used by the
                masked baseline only.
        Returns:
            (1, 1, H_pad, W_pad) prediction clamped to [0.0, 1.0].
        """
        arch = self.cfg.model.architecture
        if arch == "baseline_unet":
            bm_pad, _, _ = self._to_model_grid(brain_mask_slice, mode="nearest")
            ctx_pad = torch.cat([ctx_pad, bm_pad], dim=1)

        if arch.startswith("spike_"):
            pred_pad, _ = self.model(ctx_pad)
        else:
            pred_pad = self.model(ctx_pad)

        return torch.clamp(pred_pad, 0.0, 1.0)

    def autoregressive_restore(
        self,
        volume: np.ndarray,
        start_idx: int,
        end_idx: int,
        direction: str = "forward",
        mask_volume: Optional[np.ndarray] = None,
        disable_pbar: bool = False,
    ) -> np.ndarray:
        """
        Synthesizes a contiguous 3D longitudinal sequence via sequential autoregression.

        Generated slices are fed back on the model grid (padded_size). Each one is
        resampled to native resolution once, for the returned volume only, so
        interpolation error does not accumulate over the rollout.

        Args:
            volume:      (Z, H, W) input volume in [0.0, 1.0].
            start_idx:   Starting slice index.
            end_idx:     Ending slice index.
            direction:   'forward' (0 -> Z) or 'backward' (Z -> 0).
            mask_volume: Optional (Z, H, W) pathology void mask for teacher-forced inpainting.
        """
        recon_vol = volume.copy()
        n_ctx = self.cfg.data.neighborhood
        h_orig, w_orig = volume.shape[1], volume.shape[2]

        if direction == "forward":
            iter_range = list(range(start_idx, end_idx))
            ctx_indices = list(range(start_idx - n_ctx, start_idx))
        else:
            iter_range = list(range(end_idx - 1, start_idx - 1, -1))
            ctx_indices = list(range(end_idx + n_ctx - 1, end_idx - 1, -1))

        # Letterbox geometry is shared by every slice of the volume
        _, scale, pads = self._to_model_grid(volume[0])
        inside, _, _ = self._to_model_grid(
            np.ones((h_orig, w_orig), dtype=np.float32), mode="nearest"
        )

        def real_context(z: int) -> torch.Tensor:
            """Real slice on the model grid, with its pathology void zeroed."""
            slice_np = volume[z]
            if mask_volume is not None:
                slice_np = slice_np * (mask_volume[z] <= 0).astype(np.float32)
            return self._to_model_grid(slice_np)[0]

        buffer = deque((real_context(z) for z in ctx_indices), maxlen=n_ctx)

        pbar = tqdm(
            iter_range,
            desc=f"AR {direction.capitalize()} Rollout ({self.cfg.model.name})",
            leave=False,
            disable=disable_pbar,
        )

        for z in pbar:
            bm_slice = (volume[z] > 0.01).astype(np.float32)
            pred_pad = self._predict_padded(
                torch.cat(list(buffer), dim=1), bm_slice
            )
            pred_slice = GeometryOps.inverse_resize_pad(
                pred_pad, (h_orig, w_orig), scale, pads, mode="bicubic"
            )
            pred_slice = (
                torch.clamp(pred_slice, 0.0, 1.0).squeeze().cpu().numpy()
            )

            if mask_volume is not None:
                # Teacher Forcing: blend prediction strictly into pathological void.
                # Voids are zeroed in the context, so no prediction is fed back.
                void_target = (mask_volume[z] > 0).astype(np.float32)
                recon_vol[z] = (pred_slice * void_target) + (
                    volume[z] * (1.0 - void_target)
                )
                buffer.append(real_context(z))
            else:
                # Pure Autoregression (Drift exposure mode). Letterbox borders are
                # reset to zero, as in training.
                recon_vol[z] = pred_slice
                buffer.append(pred_pad * inside)

        return recon_vol
