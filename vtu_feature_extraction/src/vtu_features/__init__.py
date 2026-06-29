"""从 VTU 等 3D 网格模型中提取机器学习特征。"""

from .extractor import VTUFeatureExtractor, extract_features_from_file

__all__ = ["VTUFeatureExtractor", "extract_features_from_file"]
__version__ = "0.1.0"
