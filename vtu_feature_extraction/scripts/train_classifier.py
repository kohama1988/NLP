#!/usr/bin/env python3
"""使用提取的特征训练示例分类器。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vtu_features.pipeline import split_feature_label_columns  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="基于 VTU 特征训练示例分类器")
    parser.add_argument("--features-csv", required=True, help="特征 CSV 路径")
    parser.add_argument("--label-column", default="label", help="标签列名")
    parser.add_argument("--test-size", type=float, default=0.25, help="测试集比例")
    parser.add_argument("--random-state", type=int, default=42, help="随机种子")
    parser.add_argument("--output-report", help="可选，保存 classification report 的 JSON 路径")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    df = pd.read_csv(args.features_csv)
    x, y = split_feature_label_columns(df, label_column=args.label_column)

    if y is None:
        raise ValueError(f"特征 CSV 中缺少标签列: {args.label_column}")

    labeled = y.notna()
    x = x.loc[labeled]
    y = y.loc[labeled]

    if y.nunique() < 2:
        raise ValueError("至少需要两个类别才能训练分类器")

    stratify = y if y.value_counts().min() >= 2 else None
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(n_estimators=100, random_state=args.random_state)),
        ]
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    report = classification_report(y_test, y_pred, output_dict=True)

    print(classification_report(y_test, y_pred))

    if args.output_report:
        output_path = Path(args.output_report)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False)
        print(f"报告已保存: {output_path}")


if __name__ == "__main__":
    main()
