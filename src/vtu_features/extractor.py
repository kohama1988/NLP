from __future__ import annotations

from pathlib import Path
from typing import Any

from .field_stats import extract_field_features
from .geometric import extract_geometric_features
from .loader import MeshData, load_mesh


class VTUFeatureExtractor:
    """从 VTU/VTK 网格中提取机器学习特征。"""

    def __init__(
        self,
        include_geometric: bool = True,
        include_fields: bool = True,
        include_metadata: bool = True,
    ) -> None:
        self.include_geometric = include_geometric
        self.include_fields = include_fields
        self.include_metadata = include_metadata

    def extract(self, path: str | Path) -> dict[str, Any]:
        mesh = load_mesh(path)
        return self.extract_from_mesh(mesh)

    def extract_from_mesh(self, mesh: MeshData) -> dict[str, Any]:
        features: dict[str, Any] = {}

        if self.include_metadata:
            features["file_name"] = mesh.path.name
            features["file_stem"] = mesh.path.stem
            features["file_suffix"] = mesh.path.suffix.lower()

        if self.include_geometric:
            features.update(extract_geometric_features(mesh))

        if self.include_fields:
            features.update(extract_field_features(mesh))

        return features


def extract_features_from_file(path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """便捷函数：从单个文件提取特征。"""
    return VTUFeatureExtractor(**kwargs).extract(path)
