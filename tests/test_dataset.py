import random

import nibabel as nib
import numpy as np

from spirec.configs.config import Config
from spirec.data.cache import StaticLoader
from spirec.data.dataset import AutoregressiveSliceDataset


def test_brats_gives_only_tumor_shapes_by_default(tmp_path):
    random.seed(0)

    def save(name, value):
        path = str(tmp_path / name)
        nib.save(nib.Nifti1Image(value, np.eye(4)), path)
        return path

    ixi = np.full((40, 40, 30), 1.0, dtype=np.float32)
    brats = np.full((40, 40, 30), 1.0, dtype=np.float32)
    brats[::2] = 0.5  # Stripes make real BraTS slices recognisable
    seg = np.zeros((40, 40, 30), dtype=np.uint8)
    seg[10:20, 10:20, 10:20] = 4

    pool = StaticLoader(
        Config(),
        [save("wm0.nii", ixi)],
        [{"t1": save("b_t1.nii", brats), "seg": save("b_seg.nii", seg)}],
    )
    assert pool.pool["brats"]

    config = Config()
    config.aug.prob_flip = config.aug.prob_rotate = 0.0
    dataset = AutoregressiveSliceDataset(pool, config, samples_per_epoch=60)
    samples = [dataset[i] for i in range(60)]

    assert all((s["target_slice_np"] == 1).all() for s in samples)
    assert any((s["ctx_stack_np"] == 0).any() for s in samples)
