r"""
Usage:
# Basic evaluation
python eval.py --checkpoint data/image/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt -o data/pusht_eval_output

# Evaluation with PTQ (Post-Training Quantization) using ModelOpt
# int8 with calibration size 256
python eval.py \
    --checkpoint /mnt/dongxu-fs1/data-hdd/geyuan/code/dp23rss_fork/data/outputs/2025.11.08/10.28.20_train_diffusion_transformer_hybrid_pusht_images/checkpoints/epoch\=1300-val_loss\=0.023.ckpt \
    -o data/experiments/realworld_TCL/pour_water_10.28.20_train_diffusion_transformer_hybrid_pusht_images_ptq_int8_calib_256 \
    -f tcl_dp_force.yaml \
    --quantize --ptq --ptq-format int8 --calib-size 256

"""

import sys

import numpy as np

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)

import json
import os
import pathlib

import click
import dill
import hydra
import torch
import wandb

# Import quantization utilities
from diffusion_policy.policy.quantization_utils import MODELOPT_AVAILABLE, quantize_policy_with_ptq
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from omegaconf import OmegaConf


@click.command()
@click.option("-c", "--checkpoint", required=True)
@click.option("-o", "--output_dir", required=True)
@click.option("-d", "--device", default="cuda:0")
@click.option("-f", "--from_config", default="")
@click.option(
    "-q",
    "--quantize",
    is_flag=True,
    default=False,
    help="quantize the model to accelerate inference",
)
@click.option(
    "--quantize-obs-encoder",
    is_flag=True,
    default=False,
    help="quantize the obs_encoder",
)
@click.option(
    "--ptq",
    is_flag=True,
    default=False,
    help="use ModelOpt PTQ (Post-Training Quantization) instead of simple quantization",
)
@click.option(
    "--ptq-format",
    default="int8_smoothquant",
    type=click.Choice(["int8", "int8_smoothquant", "fp8", "int4_awq"]),
    help="quantization format for PTQ",
)
@click.option(
    "--calib-size",
    default=128,
    type=int,
    help="number of calibration samples for PTQ",
)
@click.option(
    "--calib-batch-size",
    default=1,
    type=int,
    help="batch size for calibration",
)
def main(
    checkpoint,
    output_dir,
    device,
    from_config="",
    quantize=False,
    quantize_obs_encoder=False,
    ptq=False,
    ptq_format="int8_smoothquant",
    calib_size=128,
    calib_batch_size=1,
):
    if os.path.exists(output_dir):
        click.confirm(f"Output path {output_dir} already exists! Overwrite?", abort=True)
    pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

    # load checkpoint
    payload = torch.load(open(checkpoint, "rb"), pickle_module=dill)
    cfg = payload["cfg"]
    # cfg.task.env_runner.test_start_seed = 400
    if from_config != "":  # if load from a specific config
        force_cfg = OmegaConf.load(from_config)
        force_cfg.task.env_runner.test_start_seed = cfg.task.env_runner.test_start_seed
        cfg = force_cfg
        exclude_keys = [
            "model",  # skip model
            "ema_model",  # skip ema_model
            "optimizer",  # skip optimizer
        ]
    else:
        exclude_keys = None
    cls = hydra.utils.get_class(cfg._target_)
    workspace = cls(cfg, output_dir=output_dir)
    workspace: BaseWorkspace
    workspace.load_payload(payload, exclude_keys=exclude_keys, include_keys=None)
    print(f"[eval] workspace loaded from: {checkpoint}. exclude_keys={exclude_keys}")

    # Note: the normalizer of policy has a very strange loading logic!
    norm_state_dict = {
        k[len("normalizer.") :]: v
        for k, v in payload["state_dicts"]["model"].items()
        if "normalizer." in k
    }
    workspace.model.normalizer.load_state_dict(norm_state_dict)

    # get policy from workspace
    policy = workspace.model
    if cfg.training.use_ema:
        norm_state_dict = {
            k[len("normalizer.") :]: v
            for k, v in payload["state_dicts"]["ema_model"].items()
            if "normalizer." in k
        }
        workspace.ema_model.normalizer.load_state_dict(norm_state_dict)
        # policy = workspace.ema_model

    device = torch.device(device)
    policy.to(device)
    policy.eval()

    # quantize the model
    if quantize:
        if ptq and MODELOPT_AVAILABLE:
            # Use ModelOpt PTQ with the encapsulated function
            try:
                quantize_policy_with_ptq(
                    policy=policy,
                    dataset=None,  # Will be instantiated from cfg
                    cfg=cfg,
                    device=device,
                    quantize_obs_encoder=quantize_obs_encoder,
                    ptq_format=ptq_format,
                    calib_size=calib_size,
                    calib_batch_size=calib_batch_size,
                    verbose=True,
                )
            except Exception as e:
                print(f"Warning: Quantization failed: {e}")
                import traceback

                traceback.print_exc()
                print("Continuing without quantization...")
        elif ptq and not MODELOPT_AVAILABLE:
            raise ImportError(
                "ModelOpt is not available. Please install it or use --quantize without --ptq"
            )
        else:
            # Use simple dynamic quantization (original implementation)
            print("Using simple dynamic quantization...")
            if hasattr(policy, "model"):
                policy.model.eval()  # Ensure model is in eval mode
                # Prepare the model for dynamic quantization
                policy.model = torch.quantization.quantize_dynamic(
                    policy.model,
                    {
                        torch.nn.Linear,
                        torch.nn.MultiheadAttention,
                    },  # Quantize linear and attention layers
                    dtype=torch.qint8,
                )
                print("Model quantized successfully")
            else:
                print("Warning: Policy does not have a model attribute for quantization")

    # run eval
    eval_results = []
    for idx in range(100):
        cfg.task.env_runner.n_train = 0
        cfg.task.env_runner.n_test = 10
        # cfg.task.env_runner.max_steps = 110  # for quick debug
        reset_to_state = np.array(
            [  # agent,block,block_rot
                256 + 100,
                256 - 100,
                256 - 100,
                256 + 50,
                np.pi / 4,
            ]
        )
        # reset_to_state = None
        domain_shift = "size"  # in 'none', 'orange', 'texture', 'light', 'size'
        save_name = f"size_hdfree_vis@{idx:02d}"  # in 'baseline', 'orange', 'orange_hdfree', 'texture', 'light', 'size_'
        env_runner = hydra.utils.instantiate(
            cfg.task.env_runner,
            output_dir=output_dir,
            reset_to_state=reset_to_state,
            domain_shift=domain_shift,
            save_name=save_name,
        )
        runner_log = env_runner.run(policy)

        # dump log to json
        json_log = dict()
        for key, value in runner_log.items():
            if isinstance(value, wandb.sdk.data_types.video.Video):
                json_log[key] = value._path
            else:
                json_log[key] = value
        eval_results.append(json_log["test/mean_score"])

        out_path = os.path.join(output_dir, "eval_log.json")
        json.dump(json_log, open(out_path, "w"), indent=2, sort_keys=True)

        tmp_results = np.array(eval_results)
        eval_mean = np.mean(tmp_results)
        eval_std = np.std(tmp_results)
        print(
            f"[shift:{domain_shift}-save:{save_name}][{idx}/100]: "
            f"{eval_results[-1]:.4f}, mean={eval_mean:.4f}, std={eval_std:.4f}"
        )

        # (50,8,2), len=38
        print(len(env_runner.cache_actions))

    eval_results = np.array(eval_results)
    eval_mean = np.mean(eval_results)
    eval_std = np.std(eval_results)
    print(f"[Final]: mean={eval_mean:.4f}, std={eval_std:.4f}")


if __name__ == "__main__":
    main()
