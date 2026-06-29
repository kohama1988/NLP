from __future__ import annotations

from typing import Any

import numpy as np

from .loader import MeshData


def _array_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    flat = arr.reshape(arr.shape[0], -1)
    features: dict[str, float] = {
        f"{prefix}_components": float(flat.shape[1]),
    }

    for idx in range(flat.shape[1]):
        component = flat[:, idx]
        component = component[np.isfinite(component)]
        suffix = f"_{idx}" if flat.shape[1] > 1 else ""
        if component.size == 0:
            features.update(
                {
                    f"{prefix}{suffix}_mean": np.nan,
                    f"{prefix}{suffix}_std": np.nan,
                    f"{prefix}{suffix}_min": np.nan,
                    f"{prefix}{suffix}_max": np.nan,
                }
            )
            continue
        features[f"{prefix}{suffix}_mean"] = float(np.mean(component))
        features[f"{prefix}{suffix}_std"] = float(np.std(component))
        features[f"{prefix}{suffix}_min"] = float(np.min(component))
        features[f"{prefix}{suffix}_max"] = float(np.max(component))

    if flat.shape[1] > 1:
        norms = np.linalg.norm(flat, axis=1)
        norms = norms[np.isfinite(norms)]
        if norms.size:
            features[f"{prefix}_norm_mean"] = float(np.mean(norms))
            features[f"{prefix}_norm_std"] = float(np.std(norms))
            features[f"{prefix}_norm_min"] = float(np.min(norms))
            features[f"{prefix}_norm_max"] = float(np.max(norms))

    return features


def extract_field_features(mesh: MeshData) -> dict[str, Any]:
    """提取点/单元/场数据上的统计特征。"""
    features: dict[str, Any] = {
        "num_point_fields": float(len(mesh.point_data)),
        "num_cell_fields": float(len(mesh.cell_data)),
        "num_field_data": float(len(mesh.field_data)),
    }

    for name, values in sorted(mesh.point_data.items()):
        safe_name = name.replace(" ", "_").replace("/", "_")
        features.update(_array_stats(values, f"point_{safe_name}"))

    for name, values in sorted(mesh.cell_data.items()):
        safe_name = name.replace(" ", "_").replace("/", "_")
        features.update(_array_stats(values, f"cell_{safe_name}"))

    for name, values in sorted(mesh.field_data.items()):
        safe_name = name.replace(" ", "_").replace("/", "_")
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            features[f"field_{safe_name}"] = float(arr)
        else:
            features.update(_array_stats(arr, f"field_{safe_name}"))

    return features
