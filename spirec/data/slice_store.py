"""
Volumes prepared once on the model grid and shared by all training processes.

Every slice is letterboxed to the padded size exactly as in the rest of the
project and stored as float16 in one memory-mapped file. Batches are drawn from a
seeded plan, so all models with the same seed see the same data in the same order.
"""

import json
import os

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from spirec.configs.config import Config
from spirec.core.geometry import GeometryOps
from spirec.data.cache import VolumeLoader

INDEX = "index.json"
SLICES = "slices.f16"


def build_store(
    paths: Sequence[str], padded_size: Tuple[int, int], folder: str
) -> str:
    """Prepares all volumes. Does nothing if the folder already holds them."""
    names = [os.path.basename(p) for p in paths]
    if len(set(names)) != len(names):
        raise ValueError("Two volumes have the same file name")
    index_path = os.path.join(folder, INDEX)
    if os.path.exists(index_path):
        with open(index_path) as stream:
            index = json.load(stream)
        if index["requested"] == names and index["size"] == list(padded_size):
            return folder
        os.remove(index_path)

    def prepare(path: str):
        vol = VolumeLoader.load(path)
        if vol is None:
            return None
        grid, scale, pads = GeometryOps.resize_and_pad(
            torch.from_numpy(np.ascontiguousarray(vol.t1))[:, None],
            padded_size,
        )
        h, w = vol.shape[1:]
        return (
            grid[:, 0].numpy().astype(np.float16),
            [int(pads[0]), int(pads[1]), round(h * scale), round(w * scale)],
        )

    os.makedirs(folder, exist_ok=True)
    volumes, offset = {}, 0
    with open(os.path.join(folder, SLICES), "wb") as out:
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            # In small groups, so finished volumes don't pile up in memory
            for i in range(0, len(paths), 16):
                group = paths[i : i + 16]
                for path, item in zip(group, pool.map(prepare, group)):
                    if item is None:
                        continue
                    grid, box = item
                    grid.tofile(out)
                    volumes[os.path.basename(path)] = {
                        "offset": offset,
                        "depth": len(grid),
                        "box": box,
                    }
                    offset += len(grid)

    index = {"requested": names, "size": list(padded_size), "volumes": volumes}
    with open(index_path + ".tmp", "w") as stream:
        json.dump(index, stream)
    os.replace(index_path + ".tmp", index_path)  # Marks the store as complete
    return folder


@dataclass
class Plan:
    """One row per sequence: which slices to read and how to augment them."""

    names: List[str]
    starts: np.ndarray
    reverse: np.ndarray
    flip: np.ndarray
    angle: np.ndarray  # Degrees

    def __len__(self) -> int:
        return len(self.names)


class SliceStore:
    def __init__(self, folder: str):
        with open(os.path.join(folder, INDEX)) as stream:
            index = json.load(stream)
        self.volumes: Dict[str, dict] = index["volumes"]
        self.size = tuple(index["size"])
        self.slices = np.memmap(
            os.path.join(folder, SLICES), np.float16, "r"
        ).reshape(-1, *self.size)

    def read(self, name: str, start: int, count: int) -> np.ndarray:
        vol = self.volumes[name]
        if start < 0 or start + count > vol["depth"]:
            raise IndexError(f"Slices {start}+{count} are outside {name}")
        first = vol["offset"] + start
        return self.slices[first : first + count]

    def inside(self, name: str) -> np.ndarray:
        """1 where the slice is, 0 on the letterbox border."""
        top, left, h, w = self.volumes[name]["box"]
        mask = np.zeros(self.size, dtype=np.float32)
        mask[top : top + h, left : left + w] = 1
        return mask

    def usable(self, names: Sequence[str], run: int) -> List[str]:
        """Volumes that loaded and hold at least one run of slices."""
        return [
            n
            for n in names
            if self.volumes.get(n, {"depth": 0})["depth"] >= run
        ]

    def train_plan(
        self, names: Sequence[str], config: Config, seed: int, epoch: int
    ) -> Plan:
        """Sequences of one epoch. Depends on the arguments only."""
        rng = np.random.default_rng([seed, epoch])
        n = config.seq.sequences_per_epoch
        run = config.seq.max_context + config.seq.length
        names = self.usable(names, run)
        order: List[str] = []
        while len(order) < n:  # Every volume once before any repeats
            order.extend(names[i] for i in rng.permutation(len(names)))
        order = order[:n]
        room = np.array([self.volumes[v]["depth"] - run + 1 for v in order])
        aug = config.aug
        rotate = rng.random(n) < aug.prob_rotate
        return Plan(
            names=order,
            starts=(rng.random(n) * room).astype(int),
            reverse=rng.random(n) < 0.5,
            flip=rng.random(n) < aug.prob_flip,
            angle=rotate * rng.uniform(-aug.rotate_range, aug.rotate_range, n),
        )

    def val_plan(self, names: Sequence[str], config: Config) -> Plan:
        """Evenly spaced sequences without augmentation, the same every time."""
        k = config.seq.val_sequences_per_volume
        run = config.seq.max_context + config.seq.length
        rows = []
        for name in self.usable(names, run):
            last = self.volumes[name]["depth"] - run
            # The outer tenths hold little tissue
            for i, s in enumerate(np.linspace(0.1 * last, 0.9 * last, k)):
                rows.append((name, int(round(s)), i % 2 == 1))
        zeros = np.zeros(len(rows))
        return Plan(
            names=[r[0] for r in rows],
            starts=np.array([r[1] for r in rows]),
            reverse=np.array([r[2] for r in rows]),
            flip=zeros.astype(bool),
            angle=zeros,
        )

    def batches(self, plan: Plan, config: Config, device: torch.device):
        """
        Yields (slices, inside) on the device: (B, max_context + length, H, W) and
        (B, 1, H, W). Flip and rotation are the same for a whole sequence.
        """
        run = config.seq.max_context + config.seq.length
        size = config.seq.batch_size
        for i in range(0, len(plan), size):
            rows = range(i, min(i + size, len(plan)))
            stacks = []
            for r in rows:
                stack = self.read(plan.names[r], plan.starts[r], run)
                stacks.append(stack[::-1] if plan.reverse[r] else stack)
            slices = torch.from_numpy(np.stack(stacks)).to(device).float()
            inside = torch.from_numpy(
                np.stack([self.inside(plan.names[r]) for r in rows])
            )[:, None].to(device)
            flip, angle = plan.flip[i : i + size], plan.angle[i : i + size]
            if flip.any() or angle.any():
                grid = _augmentation_grid(flip, angle, slices.shape).to(device)
                slices = F.grid_sample(slices, grid, align_corners=False)
                inside = F.grid_sample(
                    inside, grid, mode="nearest", align_corners=False
                )
            yield slices, inside


def _augmentation_grid(
    flip: np.ndarray, angle: np.ndarray, shape: torch.Size
) -> torch.Tensor:
    """Sampling grid for a flip along the width and a rotation about the centre."""
    if shape[-1] != shape[-2]:
        raise ValueError("Rotation expects square slices")
    rad = np.deg2rad(angle)
    sign = np.where(flip, -1.0, 1.0)
    theta = np.zeros((len(flip), 2, 3), dtype=np.float32)
    theta[:, 0, 0], theta[:, 0, 1] = np.cos(rad) * sign, -np.sin(rad) * sign
    theta[:, 1, 0], theta[:, 1, 1] = np.sin(rad), np.cos(rad)
    return F.affine_grid(
        torch.from_numpy(theta),
        (shape[0], 1, *shape[-2:]),
        align_corners=False,
    )
