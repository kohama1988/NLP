from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from vtu_features import extract_features_from_file  # noqa: E402
from vtu_features.pipeline import extract_dataset, split_feature_label_columns  # noqa: E402


class FeatureExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sample_dir = PROJECT_ROOT / "data" / "sample_meshes"
        if not sample_dir.exists():
            from examples.generate_sample_vtu import main as generate_samples

            generate_samples()

    def test_extract_single_file(self) -> None:
        sample_path = PROJECT_ROOT / "data" / "sample_meshes" / "sample_small.vtu"
        features = extract_features_from_file(sample_path)
        self.assertEqual(features["file_stem"], "sample_small")
        self.assertEqual(features["num_points"], 4.0)
        self.assertEqual(features["num_cells"], 1.0)
        self.assertIn("point_Temperature_mean", features)
        self.assertGreater(features["total_volume"], 0.0)

    def test_batch_pipeline(self) -> None:
        output_csv = PROJECT_ROOT / "data" / "test_features.csv"
        df = extract_dataset(
            input_dir=PROJECT_ROOT / "data" / "sample_meshes",
            output_csv=output_csv,
            labels_csv=PROJECT_ROOT / "data" / "labels.csv",
        )
        self.assertEqual(len(df), 5)
        self.assertIn("label", df.columns)
        x, y = split_feature_label_columns(df)
        self.assertGreater(len(x.columns), 10)
        self.assertIsNotNone(y)
        output_csv.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
