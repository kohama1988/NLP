#!/usr/bin/env python3
"""从 VTU/VTK 网格批量提取特征并导出 CSV。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vtu_features.pipeline import extract_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="从 3D 网格文件批量提取 ML 特征")
    parser.add_argument("--input-dir", required=True, help="包含 VTU/VTK 等文件的目录")
    parser.add_argument("--output-csv", required=True, help="输出特征 CSV 路径")
    parser.add_argument("--labels-csv", help="可选标签 CSV，需包含 file_stem 与 label 列")
    parser.add_argument("--label-column", default="label", help="标签列名")
    parser.add_argument("--id-column", default="file_stem", help="与标签文件匹配的 ID 列")
    parser.add_argument("--no-recursive", action="store_true", help="不递归搜索子目录")
    parser.add_argument("--no-geometric", action="store_true", help="跳过几何特征")
    parser.add_argument("--no-fields", action="store_true", help="跳过场数据特征")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = extract_dataset(
        input_dir=args.input_dir,
        output_csv=args.output_csv,
        labels_csv=args.labels_csv,
        label_column=args.label_column,
        id_column=args.id_column,
        recursive=not args.no_recursive,
        include_geometric=not args.no_geometric,
        include_fields=not args.no_fields,
    )
    print(f"已提取 {len(df)} 个样本，共 {len(df.columns)} 列特征")
    print(f"输出: {args.output_csv}")


if __name__ == "__main__":
    main()
