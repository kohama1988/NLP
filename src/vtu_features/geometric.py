from __future__ import annotations

from typing import Any

import numpy as np

from .loader import MeshData


def _safe_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values, dtype=float).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            f"{prefix}_count": 0.0,
            f"{prefix}_mean": np.nan,
            f"{prefix}_std": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_max": np.nan,
        }
    return {
        f"{prefix}_count": float(values.size),
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_min": float(np.min(values)),
        f"{prefix}_max": float(np.max(values)),
    }


def _tetra_volume(tetra: np.ndarray) -> float:
    a, b, c, d = tetra
    return abs(np.dot(a - d, np.cross(b - d, c - d))) / 6.0


def _triangle_area(tri: np.ndarray) -> float:
    return 0.5 * np.linalg.norm(np.cross(tri[1] - tri[0], tri[2] - tri[0]))


def _cell_volumes_and_areas(mesh: MeshData) -> tuple[list[float], list[float]]:
    points = mesh.points
    volumes: list[float] = []
    areas: list[float] = []

    for cell_type, connectivity in mesh.cells:
        if connectivity.size == 0:
            continue

        if cell_type == "tetra":
            for cell in connectivity:
                tetra = points[cell]
                volumes.append(_tetra_volume(tetra))
        elif cell_type == "hexahedron":
            for cell in connectivity:
                corners = points[cell]
                center = np.mean(corners, axis=0)
                for i in range(4):
                    tetra = np.vstack([corners[i], corners[(i + 1) % 4], corners[(i + 2) % 4], center])
                    volumes.append(_tetra_volume(tetra))
                for i in range(4, 8):
                    tetra = np.vstack([corners[i], corners[(i + 1) % 4 + 4], corners[(i + 2) % 4 + 4], center])
                    volumes.append(_tetra_volume(tetra))
        elif cell_type == "triangle":
            for cell in connectivity:
                tri = points[cell]
                areas.append(_triangle_area(tri))
        elif cell_type == "quad":
            for cell in connectivity:
                quad = points[cell]
                areas.append(_triangle_area(quad[[0, 1, 2]]))
                areas.append(_triangle_area(quad[[0, 2, 3]]))

    return volumes, areas


def extract_geometric_features(mesh: MeshData) -> dict[str, Any]:
    """提取几何与拓扑特征。"""
    points = mesh.points
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    spans = maxs - mins
    center = np.mean(points, axis=0)

    cell_type_counts: dict[str, int] = {}
    total_cells = 0
    nodes_per_cell: list[int] = []
    for cell_type, connectivity in mesh.cells:
        count = int(connectivity.shape[0])
        cell_type_counts[cell_type] = cell_type_counts.get(cell_type, 0) + count
        total_cells += count
        if count > 0:
            nodes_per_cell.extend([connectivity.shape[1]] * count)

    volumes, areas = _cell_volumes_and_areas(mesh)

    features: dict[str, Any] = {
        "num_points": float(points.shape[0]),
        "num_cells": float(total_cells),
        "num_cell_types": float(len(cell_type_counts)),
        "bbox_min_x": float(mins[0]),
        "bbox_min_y": float(mins[1]),
        "bbox_min_z": float(mins[2]),
        "bbox_max_x": float(maxs[0]),
        "bbox_max_y": float(maxs[1]),
        "bbox_max_z": float(maxs[2]),
        "bbox_span_x": float(spans[0]),
        "bbox_span_y": float(spans[1]),
        "bbox_span_z": float(spans[2]),
        "bbox_volume": float(np.prod(spans)),
        "center_x": float(center[0]),
        "center_y": float(center[1]),
        "center_z": float(center[2]),
    }

    for cell_type, count in sorted(cell_type_counts.items()):
        features[f"cell_count_{cell_type}"] = float(count)

    if nodes_per_cell:
        features.update(_safe_stats(np.asarray(nodes_per_cell), "nodes_per_cell"))

    if volumes:
        features.update(_safe_stats(np.asarray(volumes), "cell_volume"))
        features["total_volume"] = float(np.nansum(volumes))

    if areas:
        features.update(_safe_stats(np.asarray(areas), "cell_area"))
        features["total_surface_area"] = float(np.nansum(areas))

    return features
