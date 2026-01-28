# 3D Eval Metrics

**统一的 3D 生成与重建评估工具库**

本仓库提供了一套完整的评估指标，专门用于评估 **Image-to-3D (图生3D)** 生成模型和 **3D Reconstruction (三维重建)** 任务的质量。仓库整合了传统的几何误差指标和前沿的多模态语义一致性指标，旨在从“形似”和“神似”两个维度对 3D 资产进行全面量化。

## 🎯 主要用途

本工具库主要解决以下两类评估需求：

1.  **Image-to-3D 评估 (语义一致性)**
    *   **目标**: 衡量生成的 3D 模型是否忠实地保留了输入参考图像的语义信息和外观特征。
    *   **方案**: 使用预训练的多模态大模型（Uni3D, ULIP2）将 3D 点云与 2D 图像映射到同一特征空间，计算余弦相似度。
    
2.  **Reconstruction 评估 (几何保真度)**
    *   **目标**: 衡量重建结果与 Ground Truth (GT) 之间的几何偏差。
    *   **方案**: 使用 Chamfer Distance (CD) 和 Mesh Distance 计算点级或面级的几何误差；使用 Visible Surface CD 评估视觉可见部分的重建质量。

## 🛠️ 支持的指标

| 分类 | 指标名称 | 适用任务 | 说明 |
|------|----------|----------|------|
| **语义/感知** | **Uni3D** | Image-to-3D | 基于 10亿+ 参数的大规模 3D-Image 预训练模型，评估语义对齐度（推荐）。 |
| | **ULIP2** | Image-to-3D | 高效的点云-图像相似度指标，基于 OpenCLIP。 |
| **几何/误差** | **Chamfer Distance (CD)** | Reconstruction | 经典的双向最近点距离，评估整体几何形状差异。 |
| | **Visible Surface CD** | Reconstruction | **(特色)** 仅计算从外部可见表面的 CD，抗内部几何干扰，更符合视觉感知。 |
| | **Mesh Distance** | Reconstruction | 点到网格表面的精确距离，适用于高精度重建评估。 |

## 🚀 快速开始

### 安装

```bash
pip install -r requirements.txt
# 推荐安装 pointnet2_ops 以加速采样
pip install "pointnet2_ops @ git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"
```

### 1. 评估 Image-to-3D (语义相似度)

计算生成的 3D 模型与输入参考图像的 Uni3D 相似度：

```python
from metrics import create_metric, Uni3DMetric
from PIL import Image

# 初始化指标 (自动下载预训练权重)
# 推荐使用 'uni3d-g' (Giant) 以获得最佳评估性能
uni3d = Uni3DMetric.from_pretrained('uni3d-g', device='cuda')

# 加载数据
image = Image.open('input_image.png')
# 支持 .obj, .glb, .ply 等格式
pc_emb = uni3d.encode_mesh(['generated_model.glb']) 

# 计算相似度
score = uni3d.compute(pc_emb, image)
print(f"Image-to-3D Consistency Score: {score:.4f}")
```

### 2. 评估 Reconstruction (几何误差)

计算重建模型与 GT 模型之间的 Visible Surface Chamfer Distance：

```python
from metrics import VisibleSurfaceCD

# 初始化 (num_views=100 用于多视角深度图渲染)
vcd = VisibleSurfaceCD(num_views=100, device='cuda')

# 计算
result = vcd.compute_from_mesh(
    'reconstructed_mesh.obj', 
    'ground_truth.obj', 
    npoints=100000
)

print(f"Visible CD: {result['CD']:.6f}")
print(f"F-score: {result['F-score']:.6f}")
```

## 📂 目录结构

```text
.
├── metrics/             # 核心指标实现
│   ├── uni3d/          # Uni3D 多模态指标
│   ├── ulip2/          # ULIP2 多模态指标
│   ├── chamfer/        # Chamfer Distance & Visible Surface CD
│   ├── mesh_distance/  # Mesh Distance
│   └── common/         # 数据加载与处理工具
├── tests/              # 测试脚本
└── pc_data/            # 示例数据
```

## 📝 引用

如果使用了本仓库中的指标，请参考相关论文：
- Uni3D: Exploring Unified 3D Representation at Scale
- ULIP-2: Towards Scalable Multimodal Pre-training
