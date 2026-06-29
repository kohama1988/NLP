#!/usr/bin/env python3
"""生成用于演示的示例 VTU 文件。"""

from __future__ import annotations

import argparse
from pathlib import Path

import meshio
import numpy as np


def make_tetra_mesh(
    scale: float,
    offset: tuple[float, float, float],
    temperature: float,
    pressure: float,
) -> meshio.Mesh:
    base = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 1.0],
        ],
        dtype=float,
    )
    points = base * scale + np.array(offset)
    cells = [("tetra", np.array([[0, 1, 2, 3]], dtype=int))]
    point_data = {
        "Temperature": np.full(points.shape[0], temperature),
        "Pressure": np.full(points.shape[0], pressure),
    }
    cell_data = {
        "MaterialId": [np.array([1], dtype=int)],
    }
    return meshio.Mesh(points=points, cells=cells, point_data=point_data, cell_data=cell_data)


def main() -> None:
    parser = argparse.ArgumentParser(description="生成示例 VTU 文件")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "sample_meshes",
    )
    args = parser.parse_args()

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = [
        ("sample_small", 1.0, (0.0, 0.0, 0.0), 20.0, 101325.0),
        ("sample_medium", 2.5, (1.0, 0.0, 0.0), 35.0, 150000.0),
        ("sample_large", 4.0, (2.0, 1.0, 0.5), 55.0, 220000.0),
        ("sample_small_b", 1.2, (0.2, 0.1, 0.0), 22.0, 105000.0),
        ("sample_medium_b", 2.8, (1.2, 0.1, 0.2), 38.0, 160000.0),
    ]

    for name, scale, offset, temperature, pressure in samples:
        mesh = make_tetra_mesh(scale, offset, temperature, pressure)
        meshio.write(output_dir / f"{name}.vtu", mesh)
        print(f"写入: {output_dir / f'{name}.vtu'}")


if __name__ == "__main__":
    main()
