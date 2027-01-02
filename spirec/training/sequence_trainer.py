import math
import os
import time

from itertools import islice
from typing import Dict, List, Optional

import psutil
import torch
import torch.nn as nn

from torch.utils.checkpoint import checkpoint

from spirec.configs.config import Config
from spirec.data.slice_store import SliceStore
from spirec.inference.position_norm import NormPredictor
from spirec.models.losses import SharedLoss

STAGES = ("real", "own")
OUT_OF_TIME = 75  # Exit code of a worker that stopped to fit the session


class _Recompute:
    """Calls the model without storing activations for the first n slices."""

    def __init__(self, model: nn.Module, n: int):
        self.model, self.left = model, n

    def __call__(self, *args):
        if self.left <= 0:
            return self.model(*args)
        self.left -= 1
        return checkpoint(self.model, *args, use_reentrant=False)


class SequenceTrainer:
    """
    Trains one model on sequences of slices, in two stages (see SequenceConfig).

    After every epoch the full state goes to <name>_<stage>_last.pt and the epoch
    with the lowest validation loss to <name>_<stage>_best.pt.
    """

    def __init__(
        self,
        config: Config,
        model: nn.Module,
        store: SliceStore,
        train_names: List[str],
        val_names: List[str],
        device: torch.device,
        fingerprint: str = "",
        deadline: Optional[float] = None,
    ):
        self.cfg = config
        self.model = model.to(device)
        self.predict = NormPredictor(self.model, config)
        self.store = store
        self.train_names = train_names
        self.val_plan = store.val_plan(val_names, config)
        self.device = device
        self.fingerprint = fingerprint
        self.deadline = deadline
        self.loss_fn = SharedLoss(config)
        self.amp = config.train.use_amp and device.type == "cuda"
        os.makedirs(config.data.weights_dir, exist_ok=True)

    # -- Checkpoints --------------------------------------------------------

    @staticmethod
    def path(config: Config, stage: str, kind: str) -> str:
        return os.path.join(
            config.data.weights_dir, f"{config.model.name}_{stage}_{kind}.pt"
        )

    def _save(self, stage: str, kind: str, state: dict) -> None:
        path = self.path(self.cfg, stage, kind)
        torch.save(state, path + ".tmp")
        os.replace(path + ".tmp", path)

    def load(self, stage: str, kind: str) -> Optional[dict]:
        """Reads a checkpoint into the model. None if there is none."""
        path = self.path(self.cfg, stage, kind)
        if not os.path.exists(path):
            return None
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state["fingerprint"] != self.fingerprint:
            raise RuntimeError(f"{path} belongs to a run with other settings")
        self.model.load_state_dict(state["model"])
        self.predict.remember()
        self.predict.by_position = state["norm"]
        self.predict.use("position")
        return state

    # -- Training -----------------------------------------------------------

    def _own_from(self, stage: str) -> Optional[int]:
        return self.cfg.seq.own_from if stage == "own" else None

    def _forward(self, slices, inside, stage):
        with torch.autocast(self.device.type, enabled=self.amp):
            return self.predict.run(slices, inside, self._own_from(stage))

    def _forward_train(self, slices, inside, stage):
        self.predict.model = _Recompute(
            self.model, self.cfg.snn.recompute_slices
        )
        try:
            return self._forward(slices, inside, stage)
        finally:
            self.predict.model = self.model

    def _loss(self, preds, slices):
        target = slices[:, self.cfg.seq.max_context :]
        return self.loss_fn(
            preds.flatten(0, 1)[:, None], target.flatten(0, 1)[:, None]
        )

    def _train_epoch(self, stage, epoch, optimizer, scaler) -> Dict[str, float]:
        self.predict.use("shared")  # Unused in training, but not to be exchanged
        self.model.train()
        # Stages must not repeat each other's epochs
        offset = 0 if stage == "real" else 1000
        plan = self.store.train_plan(
            self.train_names, self.cfg, self.cfg.seed, offset + epoch
        )
        totals, count, skipped = {}, 0, 0
        for slices, inside in self.store.batches(plan, self.cfg, self.device):
            optimizer.zero_grad(set_to_none=True)
            loss, parts = self._loss(
                self._forward_train(slices, inside, stage), slices
            )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm = nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            skipped += int(not torch.isfinite(norm))
            for k, v in parts.items():
                totals[k] = totals.get(k, 0) + v * len(slices)
            count += len(slices)
        out = {f"train_{k}": float(v) / count for k, v in totals.items()}
        if not math.isfinite(out["train_loss"]):
            raise FloatingPointError(f"Training loss is {out['train_loss']}")
        out["skipped_steps"] = skipped
        return out

    def calibrate(self, stage: str) -> None:
        """
        Recomputes the BatchNorm averages of every slice position, always on the
        same training sequences, so inference uses statistics of the current
        weights. The context is the same as in the training of this stage.
        """
        plan = self.store.train_plan(self.train_names, self.cfg, 0, 10**6)
        batches = self.store.batches(plan, self.cfg, self.device)
        self.predict.calibrate(
            islice(batches, self.cfg.seq.bn_calibration_batches),
            self.amp,
            self._own_from(stage),
        )
        self.predict.use("position")

    @torch.no_grad()
    def _validate(self, stage: str) -> Dict[str, float]:
        self.model.eval()
        totals, by_step, count = {}, 0, 0
        for slices, inside in self.store.batches(
            self.val_plan, self.cfg, self.device
        ):
            preds = self._forward(slices, inside, stage)
            _, parts = self._loss(preds, slices)
            for k, v in parts.items():
                totals[k] = totals.get(k, 0) + v * len(slices)
            err = (preds - slices[:, self.cfg.seq.max_context :]).abs()
            by_step = by_step + err.mean(dim=(2, 3)).sum(0)
            count += len(slices)
        out = {f"val_{k}": float(v) / count for k, v in totals.items()}
        for i, v in enumerate((by_step / count).tolist()):
            out[f"val_l1_step{i + 1}"] = v
        return out

    def _leaks(self) -> Dict[str, float]:
        """Mean learned decay, and ALIF settings, per neuron layer."""
        kinds = {
            "w_beta": ("beta", torch.sigmoid),
            "w_rho": ("rho", torch.sigmoid),
            "w_gamma": ("gamma", nn.functional.softplus),
        }
        out = {}
        for name, p in self.model.named_parameters():
            kind = name.rsplit(".", 1)[-1]
            if kind in kinds:
                label, squash = kinds[kind]
                out[f"{label}_{name}"] = float(squash(p).mean())
        return out

    def fit(self, stage: str, start: Optional[dict] = None) -> List[dict]:
        """
        Trains a stage to its last epoch, continuing if it was interrupted.

        start: weights to begin stage "own" with, instead of the best epoch of
        stage "real".
        """
        seq = self.cfg.seq
        epochs, lr = (
            (seq.epochs_real, seq.lr_real)
            if stage == "real"
            else (seq.epochs_own, seq.lr_own)
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=self.cfg.train.weight_decay,
        )
        scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp)

        history, best = [], float("inf")
        state = self.load(stage, "last")
        if state is not None:
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            history, best = state["history"], state["best"]
            print(f"[{stage}] Resuming after epoch {len(history)}", flush=True)
        elif start is not None:
            self.model.load_state_dict(start)
            self.predict.remember()
        elif stage == "own" and self.load("real", "best") is None:
            raise RuntimeError("Stage 'own' needs a finished stage 'real'")

        parent = os.getppid()
        for epoch in range(len(history) + 1, epochs + 1):
            if os.getppid() != parent:
                raise SystemExit("The notebook is gone, stopping")
            if self.deadline is not None and history:
                needed = 1.2 * history[-1]["epoch_seconds"] + 30
                if time.time() + needed > self.deadline:
                    print("Session time is used up, stopping here", flush=True)
                    raise SystemExit(OUT_OF_TIME)

            t_start = time.time()
            ratio = seq.lr_final_ratio
            progress = (epoch - 1) / max(1, epochs - 1)
            rate = lr * (
                ratio + (1 - ratio) * (1 + math.cos(math.pi * progress)) / 2
            )
            for group in optimizer.param_groups:
                group["lr"] = rate
            record = {"stage": stage, "epoch": epoch, "lr": rate}
            record.update(self._train_epoch(stage, epoch, optimizer, scaler))
            record["train_seconds"] = time.time() - t_start
            record["sequences"] = seq.sequences_per_epoch
            self.calibrate(stage)
            record.update(self._validate(stage))
            record.update(self._leaks())
            record["gpu_gb"] = (
                torch.cuda.max_memory_allocated(self.device) / 1024**3
                if self.device.type == "cuda"
                else 0.0
            )
            record["host_gb"] = psutil.virtual_memory().used / 1024**3
            record["epoch_seconds"] = time.time() - t_start
            history.append(record)

            state = {
                "fingerprint": self.fingerprint,
                "epoch": epoch,
                "model": self.model.state_dict(),
                "norm": self.predict.by_position,
                "val_loss": record["val_loss"],
            }
            is_best = record["val_loss"] < best
            if is_best:
                best = record["val_loss"]
                self._save(stage, "best", state)
            self._save(
                stage,
                "last",
                {
                    **state,
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best": best,
                    "history": history,
                },
            )
            print(
                f"[{stage}] Ep {epoch:02d}/{epochs:02d} | "
                f"Time: {record['epoch_seconds']:.1f}s | "
                f"Loss: {record['train_loss']:.4f} | "
                f"Val: {record['val_loss']:.4f}{' *' if is_best else ''} | "
                f"VRAM: {record['gpu_gb']:.2f} GB",
                flush=True,
            )
        return history
