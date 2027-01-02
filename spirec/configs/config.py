import json
import os

from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

from spirec.core.env import ENV, KAGGLE
from spirec.core.utils import logger


@dataclass
class SpikingConfig:
    """Hyperparameters governing SNN neuronal simulation under Paradigm B."""

    t_sim: int = 4  # Micro-temporal simulation steps per slice
    v_threshold: float = 1.0  # Membrane firing threshold
    initial_beta: float = 0.8  # Initial membrane potential decay constant
    initial_rho: float = 0.85  # Initial threshold decay factor for ALIF
    initial_gamma: float = (
        0.5  # Coupling coefficient for dynamic threshold adaptation
    )
    surrogate_alpha: float = (
        2.0  # Steepness parameter for ArcTan surrogate gradient
    )
    spiking: bool = True  # False: smooth activation instead of 0/1 spikes
    adaptive: bool = False  # True: ALIF neurons in 'spike_unet', else PLIF
    learnable_beta: bool = True  # Enable parametric decay estimation (PLIF)
    stateful_across_slices: bool = (
        False  # Carry membrane potential forward along z-axis
    )
    # The first slices of a training sequence whose activations are computed again
    # in the backward pass instead of being stored. Saves memory, costs time, and
    # does not change the gradients.
    recompute_slices: int = 0
    target_spike_rate: float = 0.10  # Target metabolic synaptic firing rate
    lambda_rate: float = 0.05  # Weight for firing-rate regularizer


@dataclass
class ModelConfig:
    """Architectural parameters for dense and spiking generators."""

    name: str = "spike_unet"
    architecture: str = (
        "spike_unet"  # 'vanilla_unet', 'baseline_unet', 'spike_unet'
    )
    in_channels: int = 3  # N historical context slices
    base_filters: int = 32
    use_positional_encoding: bool = False
    dropout_rate: float = 0.0


@dataclass
class DataConfig:
    """Dataset management, directory targets, and spatial sampling dimensions."""

    data_root_ixi: str = ENV.path_ixi
    data_root_brats: str = ENV.path_brats
    # Share of training slices taken from IXI, the rest come from BraTS. At 1.0
    # BraTS only provides tumor shapes for the voids, and is not validated on.
    ixi_sampling_weight: float = 1.0
    native_patch_size: Tuple[int, int] = (113, 137)
    padded_size: Tuple[int, int] = (160, 160)
    neighborhood: int = 3  # Context window size N
    input_last_target_mask: bool = (
        False  # Concatenate target spatial mask if True
    )

    # Memory pool caching limits
    ixi_cache_size: int = 120 if KAGGLE else 240
    brats_cache_size: int = 120 if KAGGLE else 240

    # Output artifact locations
    weights_dir: str = "checkpoints"
    results_dir: str = "ablation_results"
    figures_dir: str = "paper_figures"
    preload_dir: Optional[str] = (
        None  # Path to pre-computed results/weights to bypass training
    )


@dataclass
class AugmentationConfig:
    """Probabilistic corruption schedules and pathology voiding."""

    prob_glioma: float = 0.65
    brats_labels_for_void: Tuple[int, ...] = (1, 2, 4)
    prob_flip: float = 0.5
    prob_rotate: float = 0.35
    rotate_range: float = 3.5  # Degrees (+/-)
    prob_noise: float = 0.0
    noise_std: float = 0.025
    prob_blur: float = 0.0
    blur_sigma: float = 0.85


@dataclass
class TrainingConfig:
    """Hyperparameters for optimization loops."""

    batch_size: int = 32
    grad_accum_steps: int = 1  # Micro-batch accumulation multiplier
    epochs: int = 60
    learning_rate: float = 3.14159e-4
    weight_decay: float = 1e-4
    use_amp: bool = True  # Automatic Mixed Precision
    # Training batches used after each epoch to recompute BatchNorm averages
    # for inference. 0 keeps the moving averages from training.
    bn_calibration_batches: int = 20

    # Loss coefficients
    lambda_spatial: float = 1.0
    lambda_grad: float = 0.416
    lambda_spec: float = 0.078

    # Spatially weighted baseline weights
    weight_background: float = 1.0
    weight_brain: float = 14.0
    weight_tumor: float = 10.0


@dataclass
class SequenceConfig:
    """Training and evaluation on runs of consecutive slices (stateful experiment)."""

    length: int = 8  # Target slices per sequence, predicted in order
    batch_size: int = 8  # Sequences per batch
    sequences_per_epoch: int = 640
    # Real slices kept before the first target. Fixed, so that models with a
    # smaller neighborhood train on exactly the same targets.
    max_context: int = 3

    # Stage "real": every context slice is real
    epochs_real: int = 32
    lr_real: float = 3.14159e-4
    # Stage "own": starts from the best "real" epoch. Predictions from number
    # own_from onwards (counted from 0) see the model's own output as context.
    epochs_own: int = 10
    lr_own: float = 1e-4
    own_from: int = 4
    lr_final_ratio: float = 0.1  # Cosine decay to this share of the stage's rate

    val_sequences_per_volume: int = 4
    bn_calibration_batches: int = 10

    # Rollouts
    warmup: int = 8  # Real slices predicted first, to build up the state
    rollout_steps: int = 40


@dataclass
class EncodingConfig:
    """What the models see and predict (slice-events experiment)."""

    inputs: str = "slices"  # See spirec/inference/encoding.py
    threshold: float = 0.05  # Change of intensity that sends one event
    # Predict the change that is added to the last slice, not the slice itself
    predict_change: bool = False


@dataclass
class Config:
    """Root configuration object containing all operational parameters."""

    model: ModelConfig = field(default_factory=ModelConfig)
    snn: SpikingConfig = field(default_factory=SpikingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    aug: AugmentationConfig = field(default_factory=AugmentationConfig)
    train: TrainingConfig = field(default_factory=TrainingConfig)
    seq: SequenceConfig = field(default_factory=SequenceConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    seed: int = 42

    def __post_init__(self):
        # Update channel configurations dynamically
        self.model.in_channels = self.data.neighborhood + int(
            self.data.input_last_target_mask
        )

    def to_dict(self):
        return asdict(self)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        with open(filepath, "w") as stream:
            json.dump(asdict(self), stream, indent=4)
        logger.info(f"Configuration written to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "Config":
        with open(filepath, "r") as stream:
            return cls.from_dict(json.load(stream))

    @classmethod
    def from_dict(cls, payload: dict) -> "Config":
        config = cls()
        for section, parameters in payload.items():
            if not hasattr(config, section):
                continue
            if not isinstance(parameters, dict):
                setattr(config, section, parameters)
                continue
            sub_config = getattr(config, section)
            for key, val in parameters.items():
                if hasattr(sub_config, key):
                    # JSON has no tuples
                    val = tuple(val) if isinstance(val, list) else val
                    setattr(sub_config, key, val)
        return config


CFG = Config()
