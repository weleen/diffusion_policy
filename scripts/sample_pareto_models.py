"""Generate evenly spaced samples of model configurations across parameter counts."""
from __future__ import annotations

import bisect
import csv
import itertools
from dataclasses import dataclass
from typing import List, Sequence, Tuple


N_LAYERS = 8
D_MODEL = 256
MLP_BASE_EXPANSION = 4 * D_MODEL

MLP_RATIOS: Sequence[float] = (0.0, 0.4, 0.6, 0.8)
HEAD_RATIOS: Sequence[float] = (0.4, 0.6, 0.8)

# Fixed parameter components outside the Transformer layers.
FIXED_PARAMS = 547_330


@dataclass(frozen=True)
class LayerSetting:
    z: int
    mlp_ratio: float
    head_ratio: float


@dataclass(frozen=True)
class ModelSetting:
    params: int
    layers: Tuple[LayerSetting, ...]


def ff_width(ratio: float) -> int:
    """Return the integer feedforward width for the given expansion ratio."""
    return 0 if ratio == 0.0 else round(MLP_BASE_EXPANSION * ratio)


def layer_params(ratio: float) -> int:
    """Parameter count contributed by a single decoder layer with the given MLP ratio."""
    if ratio == 0.0:
        return 0
    d_ff = ff_width(ratio)
    return 8 * D_MODEL * D_MODEL + 15 * D_MODEL + (2 * D_MODEL + 1) * d_ff


def enumerate_models() -> List[ModelSetting]:
    models: List[ModelSetting] = []
    for ratios in itertools.product(MLP_RATIOS, repeat=N_LAYERS):
        total_params = FIXED_PARAMS
        layer_settings: List[LayerSetting] = []
        active_count = 0
        for layer_idx, ratio in enumerate(ratios):
            if ratio == 0.0:
                layer_settings.append(LayerSetting(0, 0.0, 0.0))
                continue
            total_params += layer_params(ratio)
            head_ratio = HEAD_RATIOS[(active_count + layer_idx) % len(HEAD_RATIOS)]
            layer_settings.append(LayerSetting(1, ratio, head_ratio))
            active_count += 1
        models.append(ModelSetting(total_params, tuple(layer_settings)))
    models.sort(key=lambda m: (m.params, tuple((ls.z, ls.mlp_ratio, ls.head_ratio) for ls in m.layers)))
    return models


def sample_evenly(models: Sequence[ModelSetting], num_samples: int) -> List[ModelSetting]:
    params_list = [m.params for m in models]
    min_params = params_list[0]
    max_params = params_list[-1]
    if num_samples == 1:
        return [models[0]]
    targets = [
        min_params + i * (max_params - min_params) / (num_samples - 1)
        for i in range(num_samples)
    ]
    selected: List[ModelSetting] = []
    used_indices: set[int] = set()
    n = len(models)
    for target in targets:
        idx = bisect.bisect_left(params_list, target)
        left = idx - 1
        right = idx
        best_index = None
        best_diff = None
        while best_index is None:
            candidates = []
            if right < n and right not in used_indices:
                candidates.append(right)
            if left >= 0 and left not in used_indices:
                candidates.append(left)
            if candidates:
                for cand in candidates:
                    diff = abs(params_list[cand] - target)
                    if best_diff is None or diff < best_diff or (
                        diff == best_diff and params_list[cand] < params_list[best_index]  # type: ignore[index]
                    ):
                        best_index = cand
                        best_diff = diff
                break
            right += 1
            left -= 1
            if right >= n and left < 0:
                raise RuntimeError("No available models left to sample")
        used_indices.add(best_index)
        selected.append(models[best_index])
    return selected


def write_csv(models: Sequence[ModelSetting], path: str) -> None:
    header = ["model_id", "total_params"]
    for layer in range(N_LAYERS):
        header.extend([
            f"layer{layer+1}_z",
            f"layer{layer+1}_mlp_ratio",
            f"layer{layer+1}_head_ratio",
        ])
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for idx, model in enumerate(models, start=1):
            row = [idx, model.params]
            for setting in model.layers:
                row.extend([setting.z, setting.mlp_ratio, setting.head_ratio])
            writer.writerow(row)


def main() -> None:
    models = enumerate_models()
    samples = sample_evenly(models, 1000)
    samples.sort(key=lambda m: m.params)
    write_csv(samples, "pareto_samples.csv")


if __name__ == "__main__":
    main()
