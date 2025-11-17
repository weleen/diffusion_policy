# 量化功能使用指南

本指南说明如何在 `eval.py` 和 `gpu_service_quantization.py` 中使用量化功能。

## 功能概述

量化功能已经封装在 `diffusion_policy/policy/quantization_utils.py` 中的 `quantize_policy_with_ptq` 函数中，可以在多个地方复用。

## 在 eval.py 中使用

### 基本用法

```bash
# 使用 int8 量化（仅量化 transformer model）
python eval.py \
    --checkpoint data/experiments/.../checkpoints/latest.ckpt \
    -o data/eval_output_ptq \
    --quantize --ptq --ptq-format int8 --calib-size 256

# 使用 int8_smoothquant 量化（量化 obs_encoder 和 transformer model）
python eval.py \
    --checkpoint data/experiments/.../checkpoints/latest.ckpt \
    -o data/eval_output_ptq_full \
    --quantize --quantize-obs-encoder --ptq --ptq-format int8_smoothquant --calib-size 256
```

### 参数说明

- `--quantize`: 启用量化
- `--quantize-obs-encoder`: 是否量化 obs_encoder（默认 False，只量化 transformer model）
- `--ptq`: 使用 ModelOpt PTQ（Post-Training Quantization）
- `--ptq-format`: 量化格式
  - `int8`: 标准 int8 量化
  - `int8_smoothquant`: int8 SmoothQuant 量化（推荐）
  - `fp8`: FP8 量化
  - `int4_awq`: int4 AWQ 量化
- `--calib-size`: 校准样本数量（默认 128，推荐 256）
- `--calib-batch-size`: 校准批次大小（默认 1）

## 在 gpu_service_quantization.py 中使用

### 配置量化参数

在 `gpu_service_quantization.py` 文件顶部修改以下变量：

```python
# Quantization settings
USE_QUANTIZATION = True  # Set to True to enable quantization
QUANTIZE_OBS_ENCODER = False  # Set to True to quantize obs_encoder
PTQ_FORMAT = "int8"  # Options: "int8", "int8_smoothquant", "fp8", "int4_awq"
CALIB_SIZE = 256  # Number of calibration samples
CALIB_BATCH_SIZE = 1  # Batch size for calibration
```

### 使用方式

量化会在 `get_agent` 函数中自动执行（如果 `USE_QUANTIZATION = True`）。量化过程：

1. 从 config 实例化数据集
2. 准备校准样本
3. 量化 obs_encoder（如果 `QUANTIZE_OBS_ENCODER = True`）
4. 量化 transformer model
5. 返回量化后的模型

### 启动服务

```bash
conda activate robodiff
cd code/dp23rss_fork
export PYTHONPATH=~/code/dp23rss_fork
CUDA_VISIBLE_DEVICES=6 uvicorn gpu_service_quantization:gpu_app --port 6070
```

## 量化函数 API

### `quantize_policy_with_ptq`

高级量化函数，封装了整个量化过程。

```python
from diffusion_policy.policy.quantization_utils import quantize_policy_with_ptq

quantized_policy = quantize_policy_with_ptq(
    policy=policy,              # Policy 模型
    dataset=None,               # 数据集（None 时从 cfg 实例化）
    cfg=cfg,                    # Config 对象
    device="cuda:0",            # 设备
    quantize_obs_encoder=False, # 是否量化 obs_encoder
    ptq_format="int8_smoothquant", # 量化格式
    calib_size=128,             # 校准样本数量
    calib_batch_size=1,         # 校准批次大小
    verbose=True,               # 是否打印详细信息
)
```

### 参数说明

- `policy`: 要量化的 policy 模型（必须具有 `model`、`normalizer`、`noise_scheduler` 属性）
- `dataset`: 用于校准的数据集（如果为 None，将从 `cfg.task.dataset` 实例化）
- `cfg`: Config 对象（当 dataset 为 None 时必需）
- `device`: 设备（可以是字符串或 torch.device）
- `quantize_obs_encoder`: 是否量化 obs_encoder
- `ptq_format`: 量化格式
- `calib_size`: 校准样本数量
- `calib_batch_size`: 校准批次大小
- `verbose`: 是否打印量化进度

### 返回值

返回量化后的 policy（原地修改，返回同一个对象）

### 异常处理

- `ImportError`: 如果 ModelOpt 不可用
- `ValueError`: 如果 policy 缺少必需的属性

## 注意事项

1. **依赖**: 需要安装 ModelOpt（`modelopt.torch.quantization`）
2. **Normalizer**: 确保 normalizer 已正确加载（在 eval.py 和 gpu_service_quantization.py 中已处理）
3. **数据集**: 数据集必须实现 `get_validation_dataset()` 方法，或者可以从 config 实例化
4. **内存**: 量化过程需要额外的内存，确保有足够的 GPU 内存
5. **性能**: 量化后的模型推理速度会提升，但可能略微影响精度

## 量化格式比较

| 格式            | 精度损失 | 速度提升 | 推荐场景           | 详细说明 |
|-----------------|---------|---------|-------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| int8            | 中等    | 高      | 平衡精度和速度     | 配置：INT8_SMOOTHQUANT_CFG、INT8_DEFAULT_CFG。算法：SmoothQuant（INT8）或 Max Calibration。支持权重和激活均量化，GPU 要求：Ampere+ |
| int8_smoothquant| 较低    | 高      | 推荐使用           | SmoothQuant 算法，精度损失较小，速度提升大。GPU 要求：Ampere+                                                                       |
| fp8             | 低      | 中等    | 需要更高精度       | 配置：FP8_DEFAULT_CFG。格式：E4M3, E5M2。权重与激活均可量化，GPU 要求：Ada(8.9+)+                                                    |
| int4_awq        | 较高    | 很高    | 极致速度优化       | 配置：INT4_AWQ_CFG、INT4_BLOCKWISE_WEIGHT_ONLY_CFG。格式：W4A16（INT4权重+FP16激活），算法：AWQ，仅权重量化，激活保持FP16。GPU要求：Ampere+ |
| w4a8_awq        | 高      | 很高    | 最高速推理，大模型 | 配置：W4A8_AWQ_BETA_CFG。格式：INT4权重+FP8激活，算法：AWQ，仅权重INT4，激活FP8，GPU要求：Ada+                                       |
| nvfp4           | 高      | 很高    | Blackwell架构专用  | 配置：NVFP4_DEFAULT_CFG、NVFP4_AWQ_LITE_CFG。格式：NVIDIA FP4（Per-Block FP4权重和激活），GPU要求：Blackwell架构                       |
| fp6（实验性）   | 未知    | 未知    | 实验特性           | 格式：FP6 (E3M2, E2M3)，仅支持动态块量化（blockwise dynamic quantization）                                                           |
| fp4（实验性）   | 未知    | 未知    | 实验特性           | 格式：FP4 (E2M1)，仅支持动态块量化                                                                                                  |

**支持的浮点格式组合：**
- FP8: (4, 3) - E4M3, (5, 2) - E5M2
- FP6: (3, 2) - E3M2, (2, 3) - E2M3
- FP4: (2, 1) - E2M1
- 其他实验组：(1, 2)、(0, 3)、(3, 0)


## 故障排除

### 问题：量化失败，提示 "Policy does not have a 'model' attribute"

**解决方案**: 确保 policy 对象具有 `model`、`normalizer` 和 `noise_scheduler` 属性。

### 问题：量化失败，提示 "ModelOpt is not available"

**解决方案**: 安装 ModelOpt：
```bash
pip install nvidia-modelopt
```

### 问题：量化失败，提示 "Dataset does not have get_validation_dataset"

**解决方案**: 确保数据集继承自 `BaseImageDataset` 或 `BaseLowdimDataset`，或者可以从 config 实例化。

### 问题：量化后精度大幅下降

**解决方案**: 
1. 增加校准样本数量（`calib_size`）
2. 尝试不同的量化格式（推荐 `int8_smoothquant` 或 `fp8`）
3. 检查校准数据集是否具有代表性

## 示例

### 完整示例：在 gpu_service_quantization.py 中使用

```python
# 在文件顶部设置量化参数
USE_QUANTIZATION = True
QUANTIZE_OBS_ENCODER = True
PTQ_FORMAT = "int8_smoothquant"
CALIB_SIZE = 256
CALIB_BATCH_SIZE = 1

# 在 get_agent 函数中，量化会自动执行
# 量化后的模型会被缓存（由于 @lru_cache()），所以只会量化一次
```

### 完整示例：在 eval.py 中使用

```bash
# 量化并评估
python eval.py \
    --checkpoint data/experiments/.../checkpoints/epoch=1300.ckpt \
    -o data/eval_output_ptq \
    -f tcl_dp_force.yaml \
    --quantize \
    --quantize-obs-encoder \
    --ptq \
    --ptq-format int8_smoothquant \
    --calib-size 256
```

## 参考

- [ModelOpt 文档](https://github.com/NVIDIA/TensorRT-Model-Optimizer)
- [量化工具模块](../diffusion_policy/policy/quantization_utils.py)

