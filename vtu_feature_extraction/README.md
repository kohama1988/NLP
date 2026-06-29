# VTU 特征提取项目

从 3D 网格模型（VTU、VTK、VTP、STL 等）中自动提取几何、拓扑与场数据统计特征，用于机器学习训练。

## 功能概览

- 读取 VTU/VTK 等常见网格格式（基于 [meshio](https://github.com/nschloe/meshio)）
- 提取几何特征：顶点数、单元数、包围盒、体积、表面积等
- 提取场数据特征：点数据/单元数据的均值、标准差、最值等
- 批量处理目录内多个模型，导出 CSV
- 可选合并标签文件，直接用于 scikit-learn 训练

## 快速开始

```bash
cd vtu_feature_extraction
pip install -r requirements.txt

# 1. 生成示例 VTU 文件
python examples/generate_sample_vtu.py

# 2. 批量提取特征
python scripts/extract_features.py \
  --input-dir data/sample_meshes \
  --output-csv data/features.csv \
  --labels-csv data/labels.csv

# 3. 训练示例分类器
python scripts/train_classifier.py --features-csv data/features.csv
```

## 项目结构

```
vtu_feature_extraction/
├── data/                    # 示例数据与标签
├── examples/                # 示例脚本
├── scripts/                 # CLI 工具
├── src/vtu_features/        # 核心库
│   ├── loader.py            # 网格加载
│   ├── geometric.py         # 几何特征
│   ├── field_stats.py       # 场数据统计
│   ├── extractor.py         # 特征提取器
│   └── pipeline.py          # 批量处理
└── requirements.txt
```

## 在 Python 中使用

```python
from pathlib import Path
import sys

sys.path.insert(0, "src")
from vtu_features import extract_features_from_file

features = extract_features_from_file("data/sample_meshes/sample_small.vtu")
print(features["num_points"], features["total_volume"])
```

## 标签文件格式

`data/labels.csv` 示例：

```csv
file_stem,label
sample_small,0
sample_medium,1
sample_large,1
```

`file_stem` 需与 VTU 文件名（不含扩展名）一致，提取时会自动合并到特征表。

## 提取的特征类型

| 类别 | 示例特征 |
|------|----------|
| 几何 | `num_points`, `num_cells`, `bbox_span_*`, `total_volume` |
| 拓扑 | `cell_count_tetra`, `nodes_per_cell_mean` |
| 场数据 | `point_Temperature_mean`, `point_Pressure_max`, `cell_MaterialId_mean` |

## 扩展建议

- 添加更多网格质量指标（长宽比、歪斜度等）
- 支持自定义特征插件
- 对接深度学习（体素化、PointNet 等）
- 支持 Paraview 导出的多时间步 VTU 序列

## 依赖

- Python 3.9+
- meshio, numpy, pandas, scikit-learn
