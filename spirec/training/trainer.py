import os
import time

from itertools import islice
from typing import Dict, List, Optional

import psutil
import torch
import torch.nn as nn

from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from spirec.configs.config import Config
from spirec.core.utils import MemoryTelemetry, set_global_seeds
from spirec.models.losses import CompositeLoss


class Trainer:
    """
    Standardized PyTorch Trainer supporting Dense Baselines and Spiking Paradigms.
    Executes mixed-precision training, gradient clipping, and validation tracking.
    """

    def __init__(
        self,
        config: Config,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        disable_pbar: bool = False,  # Flag to suppress multi-threaded TTY spam
    ):
        self.cfg = config
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.disable_pbar = disable_pbar

        self.loss_fn = CompositeLoss(config).to(self.device)
        self.grad_accum_steps: int = max(
            1, getattr(config.train, "grad_accum_steps", 1)
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
        )
        self.scaler = GradScaler(
            enabled=config.train.use_amp and self.device.type == "cuda"
        )

        os.makedirs(config.data.results_dir, exist_ok=True)
        self.telemetry = MemoryTelemetry(
            os.path.join(config.data.results_dir, f"telemetry_{config.model.name}.csv")
        )

        self.best_val_loss = float("inf")
        os.makedirs(config.data.weights_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        running_losses: Dict[str, float] = {}
        total_steps = len(self.train_loader)

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch:03d} [Train]",
            leave=False,
            disable=self.disable_pbar,  # Silences step-level tqdm
        )

        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(pbar):
            ctx_stack = batch["ctx_stack"].to(self.device, non_blocking=True)
            target_slice = batch["target_slice"].to(
                self.device, non_blocking=True
            )
            brain_mask = batch["brain_mask"].to(self.device, non_blocking=True)
            tumor_mask = batch["tumor_mask"].to(self.device, non_blocking=True)

            # Baseline baseline concatenates the target brain mask into the context
            if self.cfg.model.architecture == "baseline_unet":
                ctx_stack = torch.cat([ctx_stack, brain_mask], dim=1)

            self.optimizer.zero_grad(set_to_none=True)

            with autocast(
                enabled=self.cfg.train.use_amp and self.device.type == "cuda"
            ):
                if self.cfg.model.architecture in (
                    "spike_unet",
                    "spike_alif_unet",
                ) or self.cfg.model.architecture.startswith("spike_"):
                    pred_slice, snn_metrics = self.model(ctx_stack)
                else:
                    pred_slice = self.model(ctx_stack)
                    snn_metrics = None

                loss, loss_dict = self.loss_fn(
                    pred_slice,
                    target_slice,
                    brain_mask,
                    tumor_mask,
                    spike_rate_metrics=snn_metrics,
                )

            # Scale loss for gradient accumulation while preserving raw loss logging
            loss_scaled = loss / self.grad_accum_steps
            self.scaler.scale(loss_scaled).backward()

            # Update weights only at accumulation boundaries or on the final batch
            if (step + 1) % self.grad_accum_steps == 0 or (
                step + 1
            ) == total_steps:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            # Metric tracking
            for k, v in loss_dict.items():
                running_losses[k] = running_losses.get(k, 0.0) + (
                    v.item() if isinstance(v, torch.Tensor) else v
                )

            if not self.disable_pbar:
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})

        # Calculate epoch mean
        epoch_metrics = {k: v / total_steps for k, v in running_losses.items()}
        self.telemetry.log("TRAIN_EPOCH", epoch)
        return epoch_metrics

    @torch.no_grad()
    def recalibrate_batchnorm(self) -> None:
        """
        Recomputes BatchNorm averages with the current weights.

        The moving averages mix statistics of many past weights. In the spiking
        models a small mismatch changes which neurons fire, so the validation
        loss and rollouts jump while the training loss is steady. The weights,
        and the statistics used during training, are not affected.
        """
        n_batches = self.cfg.train.bn_calibration_batches
        norms = [
            m for m in self.model.modules() if isinstance(m, nn.BatchNorm2d)
        ]
        if n_batches <= 0 or not norms:
            return

        momenta = [m.momentum for m in norms]
        for m in norms:
            m.reset_running_stats()
            m.momentum = None  # Plain average over the calibration batches
        self.model.train()
        for batch in islice(self.train_loader, n_batches):
            ctx_stack = batch["ctx_stack"].to(self.device, non_blocking=True)
            if self.cfg.model.architecture == "baseline_unet":
                brain_mask = batch["brain_mask"].to(
                    self.device, non_blocking=True
                )
                ctx_stack = torch.cat([ctx_stack, brain_mask], dim=1)
            with autocast(
                enabled=self.cfg.train.use_amp and self.device.type == "cuda"
            ):
                self.model(ctx_stack)
        for m, momentum in zip(norms, momenta):
            m.momentum = momentum

    @torch.no_grad()
    def evaluate(self, epoch: int) -> Dict[str, float]:
        if not self.val_loader or len(self.val_loader) == 0:
            return {}

        self.model.eval()
        running_losses: Dict[str, float] = {}
        total_steps = len(self.val_loader)

        pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {epoch:03d} [Valid]",
            leave=False,
            disable=self.disable_pbar,  # Silences validation tqdm
        )

        for batch in pbar:
            ctx_stack = batch["ctx_stack"].to(self.device, non_blocking=True)
            target_slice = batch["target_slice"].to(
                self.device, non_blocking=True
            )
            brain_mask = batch["brain_mask"].to(self.device, non_blocking=True)
            tumor_mask = batch["tumor_mask"].to(self.device, non_blocking=True)

            if self.cfg.model.architecture == "baseline_unet":
                ctx_stack = torch.cat([ctx_stack, brain_mask], dim=1)

            with autocast(
                enabled=self.cfg.train.use_amp and self.device.type == "cuda"
            ):
                if self.cfg.model.architecture in (
                    "spike_unet",
                    "spike_alif_unet",
                ) or self.cfg.model.architecture.startswith("spike_"):
                    pred_slice, snn_metrics = self.model(ctx_stack)
                else:
                    pred_slice = self.model(ctx_stack)
                    snn_metrics = None

                _, loss_dict = self.loss_fn(
                    pred_slice,
                    target_slice,
                    brain_mask,
                    tumor_mask,
                    spike_rate_metrics=snn_metrics,
                )

            for k, v in loss_dict.items():
                running_losses[k] = running_losses.get(k, 0.0) + (
                    v.item() if isinstance(v, torch.Tensor) else v
                )

        eval_metrics = {k: v / total_steps for k, v in running_losses.items()}
        self.telemetry.log("VAL_EPOCH", epoch)
        return eval_metrics

    @staticmethod
    def checkpoint_path(config: Config, kind: str) -> str:
        """Path of the 'best' or 'last' checkpoint of a model."""
        return os.path.join(
            config.data.weights_dir, f"{config.model.name}_{kind}.pt"
        )

    def _raw_model(self) -> nn.Module:
        return getattr(self.model, "module", self.model)  # DataParallel

    def _save(self, kind: str, state: dict) -> None:
        """Writes a checkpoint in one step, so a crash cannot leave half a file."""
        path = self.checkpoint_path(self.cfg, kind)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _resume(self, fingerprint: Optional[str]) -> List[dict]:
        """Restores the last finished epoch and returns the epoch history."""
        path = self.checkpoint_path(self.cfg, "last")
        if fingerprint is None or not os.path.exists(path):
            return []
        state = torch.load(path, map_location=self.device)
        if state.get("fingerprint") != fingerprint:
            print("Old checkpoint has other settings or code, starting fresh")
            return []
        self._raw_model().load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        self.best_val_loss = state["best_val_loss"]
        # Without this, a restarted process would draw the first samples again
        set_global_seeds(self.cfg.seed + state["epoch"])
        torch.backends.cudnn.benchmark = False
        print(f"Resuming after epoch {state['epoch']}", flush=True)
        return state["history"]

    def load_best(self) -> dict:
        """Loads the best epoch into the model and returns its checkpoint."""
        state = torch.load(
            self.checkpoint_path(self.cfg, "best"), map_location=self.device
        )
        self._raw_model().load_state_dict(state["model_state_dict"])
        return state

    def fit(
        self, num_epochs: int, fingerprint: Optional[str] = None
    ) -> List[dict]:
        """
        Trains up to num_epochs, saving the best and the last epoch as it goes.

        Args:
            num_epochs: Total epochs, including any already finished.
            fingerprint: Identifies the run. If the last checkpoint carries the
                same one, training continues from it.
        Returns:
            One record per epoch.
        """
        parent = os.getppid()
        history = self._resume(fingerprint)
        for epoch in range(len(history) + 1, num_epochs + 1):
            if fingerprint is not None and os.getppid() != parent:
                raise SystemExit("The notebook is gone, stopping")

            t_start = time.perf_counter()
            train_loss = self.train_epoch(epoch)["total_loss"]
            seconds = time.perf_counter() - t_start
            self.recalibrate_batchnorm()
            val_loss = self.evaluate(epoch).get("total_loss", train_loss)

            vram_gb = 0.0
            if self.device.type == "cuda":
                vram_gb = torch.cuda.max_memory_allocated(self.device) / 1024**3
            ram_gb = psutil.virtual_memory().used / 1024**3
            history.append(
                {
                    "epoch": epoch,
                    "seconds": seconds,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "gpu_vram_gb": vram_gb,
                    "host_ram_gb": ram_gb,
                }
            )
            state = {
                "epoch": epoch,
                "model_state_dict": self._raw_model().state_dict(),
                "config": self.cfg.to_dict(),
                "val_loss": val_loss,
                "fingerprint": fingerprint,
            }
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self._save("best", state)
            self._save(
                "last",
                {
                    **state,
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "scaler_state_dict": self.scaler.state_dict(),
                    "best_val_loss": self.best_val_loss,
                    "history": history,
                },
            )
            print(
                f"Ep {epoch:02d}/{num_epochs:02d} | Time: {seconds:.1f}s | "
                f"Loss: {train_loss:.4f} | Val: {val_loss:.4f}"
                f"{' *' if is_best else ''} | VRAM: {vram_gb:.2f} GB | "
                f"Host RAM: {ram_gb:.1f} GB",
                flush=True,
            )
        return history
