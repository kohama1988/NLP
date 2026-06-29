from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import meshio
import numpy as np


SUPPORTED_EXTENSIONS = {".vtu", ".vtk", ".vtp", ".stl", ".obj", ".ply", ".msh"}


@dataclass(frozen=True)
class MeshData:
    """统一表示从 meshio 读入的网格数据。"""

    path: Path
    points: np.ndarray
    cells: list[tuple[str, np.ndarray]]
    point_data: dict[str, np.ndarray]
    cell_data: dict[str, np.ndarray]
    field_data: dict[str, Any]


def load_mesh(path: str | Path) -> MeshData:
    """读取 VTU/VTK 等网格文件。"""
    mesh_path = Path(path)
    if not mesh_path.exists():
        raise FileNotFoundError(f"网格文件不存在: {mesh_path}")
    if mesh_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"不支持的文件格式: {mesh_path.suffix}。"
            f"支持: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    mesh = meshio.read(mesh_path)
    points = np.asarray(mesh.points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"顶点坐标应为 (N, 3)，实际为 {points.shape}")

    cells = [(cell.type, np.asarray(cell.data)) for cell in mesh.cells]
    cell_data: dict[str, np.ndarray] = {}
    for name, blocks in mesh.cell_data.items():
        arrays = [np.asarray(block).reshape(-1) for block in blocks]
        cell_data[name] = np.concatenate(arrays) if arrays else np.array([])

    return MeshData(
        path=mesh_path,
        points=points,
        cells=cells,
        point_data={k: np.asarray(v) for k, v in mesh.point_data.items()},
        cell_data=cell_data,
        field_data=dict(mesh.field_data),
    )
