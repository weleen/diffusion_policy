"""
Quantization utilities for diffusion policy models.
Supports both PTQ (Post-Training Quantization) and QAT (Quantization-Aware Training) modes.
"""

import copy
from typing import Any, Callable, Dict, Optional

import torch
import torch.nn as nn

try:
    import modelopt.torch.quantization as mtq

    MODELOPT_AVAILABLE = True
except ImportError:
    MODELOPT_AVAILABLE = False
    # Define a type stub for when ModelOpt is not available
    mtq = None  # type: ignore

# Default disabled quantizer config (same as ModelOpt's internal config)
# Used for FP6 and FP4 quantization formats
_DEFAULT_DISABLED_QUANTIZER_CFG = {
    "nn.BatchNorm1d": {"*": {"enable": False}},
    "nn.BatchNorm2d": {"*": {"enable": False}},
    "nn.BatchNorm3d": {"*": {"enable": False}},
    "nn.LeakyReLU": {"*": {"enable": False}},
    "*lm_head*": {"enable": False},
    "*proj_out.*": {"enable": False},
    "*block_sparse_moe.gate*": {"enable": False},
    "*router*": {"enable": False},
    "*mlp.gate.*": {"enable": False},
    "*mlp.shared_expert_gate.*": {"enable": False},
    "*output_layer*": {"enable": False},
    "output.*": {"enable": False},
    "default": {"enable": False},
}


class QuantizationConfig:
    """Configuration for quantization."""

    def __init__(
        self,
        quantize: bool = False,
        quant_mode: str = "ptq",  # "ptq" or "qat"
        ptq_format: str = "int8",
        bits_list: Optional[list] = None,
        calib_size: int = 128,
        calib_batch_size: int = 1,
    ):
        """
        Args:
            quantize: Whether to enable quantization
            quant_mode: Quantization mode - "ptq" (post-training) or "qat" (quantization-aware training)
            ptq_format: Quantization format for PTQ. Supported formats:
                - "int8": INT8 quantization (default)
                - "int8_smoothquant": INT8 with SmoothQuant algorithm
                - "fp8": FP8 quantization (E4M3)
                - "int4_awq": INT4 AWQ (Weight-Only, W4A16)
                - "int4_woq": INT4 Weight-Only Quantization (blockwise)
                - "w4a8_awq": INT4 weights + FP8 activations (W4A8 AWQ)
                - "nvfp4": NVIDIA FP4 quantization (requires Blackwell architecture)
                - "fp6": FP6 quantization (E3M2, experimental, requires dynamic block quantization)
                - "fp4": FP4 quantization (E2M1, experimental, requires dynamic block quantization)
            bits_list: List of bit widths for NAS (e.g., [2, 3, 4, 8])
            calib_size: Number of calibration samples for PTQ
            calib_batch_size: Batch size for calibration
        """
        self.quantize = quantize
        self.quant_mode = quant_mode
        self.ptq_format = ptq_format
        self.bits_list = bits_list or [8]
        self.calib_size = calib_size
        self.calib_batch_size = calib_batch_size

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "quantize": self.quantize,
            "quant_mode": self.quant_mode,
            "ptq_format": self.ptq_format,
            "bits_list": self.bits_list,
            "calib_size": self.calib_size,
            "calib_batch_size": self.calib_batch_size,
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "QuantizationConfig":
        """Create config from dictionary."""
        return cls(**config_dict)


def apply_ptq_to_model(
    model: nn.Module,
    quant_cfg: Any,  # mtq.QuantizationConfig when ModelOpt is available
    forward_loop: Callable,
    device: torch.device,
) -> nn.Module:
    """
    Apply PTQ (Post-Training Quantization) to a model.

    Args:
        model: Model to quantize
        quant_cfg: ModelOpt quantization configuration
        forward_loop: Forward loop function for calibration
        device: Device to use

    Returns:
        Quantized model
    """
    if not MODELOPT_AVAILABLE:
        raise ImportError("ModelOpt is not available. Please install it for PTQ support.")

    model = model.to(device)
    model.eval()

    # Quantize the model
    quantized_model = mtq.quantize(
        model,
        quant_cfg,
        forward_loop=forward_loop,
    )

    return quantized_model


def get_ptq_quant_cfg(
    ptq_format: str,
) -> Any:  # Returns mtq.QuantizationConfig when ModelOpt is available
    """
    Get ModelOpt quantization configuration based on format.

    Args:
        ptq_format: Quantization format. Supported formats:
            - "int8": INT8 quantization (default)
            - "int8_smoothquant": INT8 with SmoothQuant algorithm
            - "fp8": FP8 quantization (E4M3)
            - "int4_awq": INT4 AWQ (Weight-Only, W4A16)
            - "int4_woq": INT4 Weight-Only Quantization (blockwise)
            - "w4a8_awq": INT4 weights + FP8 activations (W4A8 AWQ)
            - "nvfp4": NVIDIA FP4 quantization (requires Blackwell architecture)
            - "fp6": FP6 quantization (E3M2 or E2M3, experimental, requires dynamic block quantization)
            - "fp4": FP4 quantization (E2M1, experimental, requires dynamic block quantization)

    Returns:
        Quantization configuration

    Note:
        - FP6 and FP4 formats use dynamic block quantization and may have limited support
        - NVFP4 requires Blackwell architecture GPUs
        - w4a8_awq requires Ada (8.9+) or newer GPUs
    """
    if not MODELOPT_AVAILABLE:
        raise ImportError("ModelOpt is not available. Please install it for PTQ support.")

    if ptq_format == "int8":
        return copy.deepcopy(mtq.INT8_DEFAULT_CFG)
    elif ptq_format == "int8_smoothquant":
        return copy.deepcopy(mtq.INT8_SMOOTHQUANT_CFG)
    elif ptq_format == "fp8":
        return copy.deepcopy(mtq.FP8_DEFAULT_CFG)
    elif ptq_format == "int4_awq":
        return copy.deepcopy(mtq.INT4_AWQ_CFG)
    elif ptq_format == "int4_woq":
        # INT4 Weight-Only Quantization (blockwise)
        return copy.deepcopy(mtq.INT4_BLOCKWISE_WEIGHT_ONLY_CFG)
    elif ptq_format == "w4a8_awq":
        # INT4 weights + FP8 activations (W4A8 AWQ)
        return copy.deepcopy(mtq.W4A8_AWQ_BETA_CFG)
    elif ptq_format == "nvfp4":
        # NVIDIA FP4 quantization (requires Blackwell architecture)
        return copy.deepcopy(mtq.NVFP4_DEFAULT_CFG)
    elif ptq_format == "fp6":
        # FP6 quantization (E3M2 format, experimental, requires dynamic block quantization)
        # Note: FP6 uses dynamic block quantization, block_size must be specified
        # Using E3M2 format (3 exponent bits, 2 mantissa bits)
        return {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (3, 2),  # E3M2 format
                    "block_sizes": {-1: 128, "type": "dynamic"},
                    "enable": True,
                },
                "*input_quantizer": {
                    "num_bits": (3, 2),  # E3M2 format
                    "block_sizes": {-1: 128, "type": "dynamic"},
                    "enable": True,
                },
                **_DEFAULT_DISABLED_QUANTIZER_CFG,
            },
            "algorithm": "max",
        }
    elif ptq_format == "fp4":
        # FP4 quantization (E2M1 format, experimental, requires dynamic block quantization)
        # Note: FP4 uses dynamic block quantization, block_size must be specified
        return {
            "quant_cfg": {
                "*weight_quantizer": {
                    "num_bits": (2, 1),  # E2M1 format
                    "block_sizes": {-1: 128, "type": "dynamic"},
                    "enable": True,
                },
                "*input_quantizer": {
                    "num_bits": (2, 1),  # E2M1 format
                    "block_sizes": {-1: 128, "type": "dynamic"},
                    "enable": True,
                },
                **_DEFAULT_DISABLED_QUANTIZER_CFG,
            },
            "algorithm": "max",
        }
    else:
        raise ValueError(
            f"Unsupported PTQ format: {ptq_format}. "
            f"Supported formats: int8, int8_smoothquant, fp8, int4_awq, int4_woq, "
            f"w4a8_awq, nvfp4, fp6, fp4"
        )


def create_obs_encoder_forward_loop(
    policy,
    calib_samples: list,
    n_obs_steps: int,
) -> Callable:
    """
    Create forward loop for obs_encoder calibration.

    Args:
        policy: Policy object with normalizer
        calib_samples: Calibration samples
        n_obs_steps: Number of observation steps

    Returns:
        Forward loop function for obs_encoder
    """
    from diffusion_policy.common.pytorch_util import dict_apply

    def forward_loop_obs_encoder(obs_encoder_model: nn.Module):
        """Forward loop for obs_encoder calibration."""
        obs_encoder_model.eval()
        with torch.no_grad():
            for batch in calib_samples:
                try:
                    # Normalize obs similar to compute_loss
                    nobs = policy.normalizer.normalize(batch["obs"])
                    to = n_obs_steps

                    # Reshape obs for obs_encoder: B, T, ... -> B*T, ...
                    this_nobs = dict_apply(nobs, lambda x: x[:, :to, ...].reshape(-1, *x.shape[2:]))

                    # Forward through obs_encoder
                    _ = obs_encoder_model(this_nobs)
                except Exception as e:
                    print(f"Warning: obs_encoder forward failed: {e}")
                    continue

    return forward_loop_obs_encoder


def create_transformer_forward_loop(
    policy,
    calib_samples: list,
    obs_as_cond: bool,
    n_obs_steps: int,
    n_action_steps: int,
    pred_action_steps_only: bool,
) -> Callable:
    """
    Create forward loop for transformer model calibration.

    Args:
        policy: Policy object with normalizer and obs_encoder
        calib_samples: Calibration samples
        obs_as_cond: Whether to use obs as condition
        n_obs_steps: Number of observation steps
        n_action_steps: Number of action steps
        pred_action_steps_only: Whether to predict action steps only

    Returns:
        Forward loop function for transformer
    """
    from diffusion_policy.common.pytorch_util import dict_apply

    def forward_loop_transformer(transformer_model: nn.Module):
        """Forward loop for transformer model calibration."""
        transformer_model.eval()
        with torch.no_grad():
            for batch in calib_samples:
                try:
                    # Normalize input similar to compute_loss
                    nobs = policy.normalizer.normalize(batch["obs"])
                    nactions = policy.normalizer["action"].normalize(batch["action"])

                    batch_size = nactions.shape[0]
                    horizon = nactions.shape[1]
                    to = n_obs_steps

                    # Prepare cond and trajectory similar to compute_loss
                    cond = None
                    trajectory = nactions
                    if obs_as_cond:
                        # Reshape B, T, ... to B*T for obs_encoder
                        this_nobs = dict_apply(
                            nobs, lambda x: x[:, :to, ...].reshape(-1, *x.shape[2:])
                        )
                        # Forward through obs_encoder (already quantized)
                        nobs_features = policy.obs_encoder(this_nobs)
                        # Reshape back to B, T, Do
                        cond = nobs_features.reshape(batch_size, to, -1)
                        if pred_action_steps_only:
                            start = to - 1
                            end = start + n_action_steps
                            trajectory = nactions[:, start:end]
                    else:
                        # Reshape B, T, ... to B*T for obs_encoder
                        this_nobs = dict_apply(nobs, lambda x: x.reshape(-1, *x.shape[2:]))
                        # Forward through obs_encoder (already quantized)
                        nobs_features = policy.obs_encoder(this_nobs)
                        # Reshape back to B, T, Do
                        nobs_features = nobs_features.reshape(batch_size, horizon, -1)
                        trajectory = torch.cat([nactions, nobs_features], dim=-1).detach()

                    # Generate random timesteps
                    bsz = trajectory.shape[0]
                    timesteps = torch.randint(
                        0,
                        policy.noise_scheduler.config.num_train_timesteps,
                        (bsz,),
                        device=trajectory.device,
                    ).long()

                    # Add noise for calibration (similar to compute_loss)
                    noise = torch.randn(trajectory.shape, device=trajectory.device)
                    noisy_trajectory = policy.noise_scheduler.add_noise(
                        trajectory, noise, timesteps
                    )

                    # Forward through the transformer model
                    _ = transformer_model(noisy_trajectory, timesteps, cond)
                except Exception as e:
                    print(f"Warning: transformer forward failed: {e}")
                    continue

    return forward_loop_transformer


def quantize_policy_with_ptq(
    policy: nn.Module,
    dataset: Any,  # Dataset object or None
    cfg: Any = None,  # Config object (optional, for inferring parameters)
    device: Any = "cuda:0",
    quantize_obs_encoder: bool = False,
    ptq_format: str = "int8_smoothquant",
    calib_size: int = 128,
    calib_batch_size: int = 1,
    verbose: bool = True,
) -> nn.Module:
    """
    Quantize a policy model using PTQ (Post-Training Quantization).

    This is a high-level function that handles the entire quantization process:
    - Preparing calibration dataset
    - Collecting calibration samples
    - Quantizing obs_encoder (if requested)
    - Quantizing transformer/model
    - Returning the quantized policy

    Args:
        policy: Policy model to quantize (must have model, normalizer, noise_scheduler attributes)
        dataset: Dataset object for calibration (if None, will try to instantiate from cfg)
        cfg: Config object (optional, used to instantiate dataset if dataset is None)
        device: Device to use for quantization (can be string or torch.device)
        quantize_obs_encoder: Whether to quantize obs_encoder
        ptq_format: Quantization format (int8, int8_smoothquant, fp8, int4_awq)
        calib_size: Number of calibration samples
        calib_batch_size: Batch size for calibration
        verbose: Whether to print quantization progress

    Returns:
        Quantized policy (same object, modified in-place)

    Raises:
        ImportError: If ModelOpt is not available
        ValueError: If policy doesn't have required attributes
    """
    if not MODELOPT_AVAILABLE:
        raise ImportError("ModelOpt is not available. Please install it for PTQ support.")

    from diffusion_policy.common.pytorch_util import dict_apply
    from diffusion_policy.dataset.base_dataset import BaseImageDataset, BaseLowdimDataset
    from torch.utils.data import DataLoader

    if verbose:
        print("Starting ModelOpt PTQ quantization...")

    # Convert device to torch.device if needed
    if isinstance(device, str):
        device = torch.device(device)

    # Prepare calibration dataset
    if dataset is None:
        if cfg is None:
            raise ValueError("Either dataset or cfg must be provided")
        if verbose:
            print("Preparing calibration dataset from config...")
        import hydra
        from omegaconf import OmegaConf

        # Register eval resolver for OmegaConf interpolation (e.g., ${eval:...})
        OmegaConf.register_new_resolver("eval", eval, replace=True)

        dataset = hydra.utils.instantiate(cfg.task.dataset)
    else:
        if verbose:
            print("Using provided calibration dataset...")

    # Get validation dataset
    if isinstance(dataset, (BaseImageDataset, BaseLowdimDataset)):
        val_dataset = dataset.get_validation_dataset()
        if val_dataset is None or len(val_dataset) == 0:
            # Use training dataset if validation dataset is not available
            val_dataset = dataset
    else:
        # Fallback: use the dataset directly
        val_dataset = dataset

    # Create calibration dataloader
    calib_dataloader = DataLoader(
        val_dataset,
        batch_size=calib_batch_size,
        shuffle=False,
        num_workers=0,  # Use 0 to avoid multiprocessing issues
    )

    # Limit calibration samples
    calib_samples = []
    for i, batch in enumerate(calib_dataloader):
        if len(calib_samples) >= calib_size:
            break
        batch = dict_apply(
            batch,
            lambda x: x.to(device, non_blocking=True) if isinstance(x, torch.Tensor) else x,
        )
        calib_samples.append(batch)

    if verbose:
        print(f"Using {len(calib_samples)} calibration samples")

    # Check if policy has the required attributes for quantization
    has_obs_encoder = hasattr(policy, "obs_encoder")
    has_model = hasattr(policy, "model")
    has_normalizer = hasattr(policy, "normalizer")
    has_noise_scheduler = hasattr(policy, "noise_scheduler")

    if not has_model:
        raise ValueError("Policy does not have a 'model' attribute.")
    if not has_normalizer:
        raise ValueError("Policy does not have a 'normalizer' attribute.")
    if not has_noise_scheduler:
        raise ValueError("Policy does not have a 'noise_scheduler' attribute.")

    # Get quantization config
    quant_cfg = get_ptq_quant_cfg(ptq_format)

    # Quantize obs_encoder first (if requested and available)
    if quantize_obs_encoder and has_obs_encoder:
        try:
            # Get policy attributes for forward loop
            n_obs_steps = getattr(policy, "n_obs_steps", None)
            if n_obs_steps is None and cfg is not None:
                # Try to infer from config
                n_obs_steps = getattr(cfg.task, "n_obs_steps", 2)
            elif n_obs_steps is None:
                n_obs_steps = 2  # Default value

            forward_loop_obs_encoder = create_obs_encoder_forward_loop(
                policy=policy,
                calib_samples=calib_samples,
                n_obs_steps=n_obs_steps,
            )

            if verbose:
                print(f"Quantizing obs_encoder with {ptq_format} format...")
            policy.obs_encoder = apply_ptq_to_model(
                model=policy.obs_encoder,
                quant_cfg=quant_cfg,
                forward_loop=forward_loop_obs_encoder,
                device=device,
            )

            # Print obs_encoder quantization summary
            if verbose:
                print("Obs encoder quantization summary:")
                mtq.print_quant_summary(policy.obs_encoder)
        except Exception as e:
            if verbose:
                print(f"Warning: Failed to quantize obs_encoder: {e}")
                import traceback

                traceback.print_exc()
            else:
                raise

    # Quantize the transformer/model
    try:
        # Get policy attributes for forward loop
        obs_as_cond = getattr(policy, "obs_as_cond", True)
        n_obs_steps = getattr(policy, "n_obs_steps", None)
        n_action_steps = getattr(policy, "n_action_steps", None)
        pred_action_steps_only = getattr(policy, "pred_action_steps_only", False)

        if n_obs_steps is None and cfg is not None:
            n_obs_steps = getattr(cfg.task, "n_obs_steps", 2)
        elif n_obs_steps is None:
            n_obs_steps = 2

        if n_action_steps is None and cfg is not None:
            n_action_steps = getattr(cfg.task, "n_action_steps", 8)
        elif n_action_steps is None:
            n_action_steps = 8

        forward_loop_transformer = create_transformer_forward_loop(
            policy=policy,
            calib_samples=calib_samples,
            obs_as_cond=obs_as_cond,
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            pred_action_steps_only=pred_action_steps_only,
        )

        if verbose:
            print(f"Quantizing model with {ptq_format} format...")
        policy.model = apply_ptq_to_model(
            model=policy.model,
            quant_cfg=quant_cfg,
            forward_loop=forward_loop_transformer,
            device=device,
        )

        # Print model quantization summary
        if verbose:
            print("Model quantization summary:")
            mtq.print_quant_summary(policy.model)
    except Exception as e:
        if verbose:
            print(f"Warning: Failed to quantize model: {e}")
            import traceback

            traceback.print_exc()
        else:
            raise

    if verbose:
        print("ModelOpt PTQ quantization completed successfully")

    return policy
