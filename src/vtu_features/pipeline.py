from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from .extractor import VTUFeatureExtractor
from .loader import SUPPORTED_EXTENSIONS


def discover_mesh_files(
    input_dir: str | Path,
    recursive: bool = True,
) -> list[Path]:
    root = Path(input_dir)
    if not root.exists():
        raise FileNotFoundError(f"输入目录不存在: {root}")

    pattern = "**/*" if recursive else "*"
    files = [
        path
        for path in root.glob(pattern)
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def extract_dataset(
    input_dir: str | Path,
    output_csv: str | Path,
    labels_csv: str | Path | None = None,
    label_column: str = "label",
    id_column: str = "file_stem",
    recursive: bool = True,
    include_geometric: bool = True,
    include_fields: bool = True,
) -> pd.DataFrame:
    """批量提取特征并导出 CSV，可选合并标签文件。"""
    mesh_files = discover_mesh_files(input_dir, recursive=recursive)
    if not mesh_files:
        raise FileNotFoundError(f"在 {input_dir} 中未找到支持的网格文件")

    extractor = VTUFeatureExtractor(
        include_geometric=include_geometric,
        include_fields=include_fields,
        include_metadata=True,
    )

    rows: list[dict] = []
    for mesh_file in mesh_files:
        features = extractor.extract(mesh_file)
        features["source_path"] = str(mesh_file)
        rows.append(features)

    df = pd.DataFrame(rows)

    if labels_csv:
        labels = pd.read_csv(labels_csv)
        if id_column not in labels.columns:
            raise ValueError(f"标签文件缺少 ID 列: {id_column}")
        if label_column not in labels.columns:
            raise ValueError(f"标签文件缺少标签列: {label_column}")
        df = df.merge(labels[[id_column, label_column]], on=id_column, how="left")

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def split_feature_label_columns(
    df: pd.DataFrame,
    label_column: str = "label",
) -> tuple[pd.DataFrame, pd.Series | None]:
    """将特征表拆分为 X 和 y。"""
    meta_columns = {"file_name", "file_stem", "file_suffix", "source_path"}
    feature_columns = [col for col in df.columns if col not in meta_columns | {label_column}]
    x = df[feature_columns]
    y = df[label_column] if label_column in df.columns else None
    return x, y
