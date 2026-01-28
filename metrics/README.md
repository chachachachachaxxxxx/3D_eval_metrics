# Evaluation Metrics

统一的 3D 评估指标库，支持点云距离和多模态相似度计算。

## 安装

```bash
pip install torch torchvision pytorch3d trimesh
pip install timm open_clip_torch easydict huggingface_hub tqdm

# 可选：加速 FPS 采样
pip install "pointnet2_ops @ git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"
```

安装为可编辑包（推荐）：

```bash
cd evaluation
pip install -e .
```

## 快速开始

```python
from metrics import ChamferDistance, MeshDistance, ULIP2Metric, Uni3DMetric, VisibleSurfaceCD

# 或使用工厂函数
from metrics import create_metric
metric = create_metric('chamfer')
```

## 支持的指标

| 指标 | 类型 | 用途 |
|------|------|------|
| `ChamferDistance` | 几何距离 | 点云 Chamfer 距离 |
| `VisibleSurfaceCD` | 几何距离 | 可见外表面 CD + F-score |
| `MeshDistance` | 几何距离 | 网格点面距离 |
| `ULIP2Metric` | 多模态相似度 | ULIP2 点云-图像相似度 |
| `Uni3DMetric` | 多模态相似度 | Uni3D 点云-图像相似度 |

---

## 1. Chamfer Distance

计算两个点云之间的双向最近点平均距离。

```python
from metrics import ChamferDistance

cd = ChamferDistance()
dist = cd.compute_from_mesh('a.obj', 'b.obj', npoints=10000)
```

### 可见外表面 CD (Visible Surface CD)

仅考虑从外部可见的几何表面（类似渲染效果），用于评估“外壳”质量。

```python
from metrics import VisibleSurfaceCD

# 初始化 (默认 100 视角)
vcd = VisibleSurfaceCD(num_views=100)

# 计算 (会自动渲染深度图并反投影)
# 返回: {'CD': float, 'F-score': float, 'precision': float, 'recall': float}
result = vcd.compute_from_mesh('a.obj', 'b.obj', npoints=1000000)

print(f"Visible CD: {result['CD']:.6f}")
print(f"F-score: {result['F-score']:.6f}")
```

---

## 2. Mesh Distance

计算两个网格之间的双向点面平均距离。

```python
from metrics import MeshDistance

md = MeshDistance()

# 从 mesh 文件计算
dist = md.compute_from_mesh('a.obj', 'b.obj', npoints=10000)
print(f"MD: {dist.item():.6f}")
```

---

## 3. ULIP2 Metric

基于 ULIP-2 的点云-图像相似度计算。

### 模型选项

| 模型 | 点数 | 输入 | 图像编码器 | 说明 |
|------|------|------|------------|------|
| `8k` | 8192 | xyz | SLIP ViT-B | 轻量级 |
| `10k` | 10000 | xyz+rgb | OpenCLIP ViT-bigG-14 | 精度更高 (推荐) |

### 使用示例

```python
from metrics import ULIP2Metric
from PIL import Image

# 初始化（首次自动下载权重）
metric = ULIP2Metric(model_type='10k')

# 从 mesh 编码
embeddings = metric.encode_mesh(['a.obj', 'b.obj', 'c.glb'])
similarity = embeddings[0] @ embeddings[1]
print(f"相似度: {similarity.item():.4f}")

# 计算点云-图像相似度
from metrics.common import load_pc
pc = load_pc('model.obj', npoints=10000, use_color=True)
image = Image.open('image.png')
sim = metric.compute(pc, image)
```

### 批量评估

```python
from metrics import ULIP2Metric
from metrics.common import create_dataloader

metric = ULIP2Metric(model_type='10k')

dataloader = create_dataloader(
    data_path='data.txt',           # 每行: model_path,image_path
    preprocess=metric.preprocess,
    batch_size=4,
    npoints=metric.npoints,
    use_color=metric.use_color,
)

result = metric.evaluate_dataset(dataloader, return_details=True)
print(f"平均相似度: {result['mean_similarity']:.4f}")
```

---

## 4. Uni3D Metric

基于 Uni3D 的点云-图像相似度计算。

### 模型选项

| 模型 | 点云编码器 | 图像编码器 | Embedding 维度 |
|------|------------|------------|----------------|
| `uni3d-g` | EVA-Giant | EVA02-E-14-plus | 1024 |
| `uni3d-b` | EVA-Base | EVA02-E-14-plus | 512 |

### 使用示例

```python
from metrics import Uni3DMetric

# 自动下载权重
metric = Uni3DMetric.from_pretrained('uni3d-g')

# 或指定本地权重
# metric = Uni3DMetric(model_name='uni3d-g', ckpt_path='/path/to/model.pt')

# 从 mesh 编码
embeddings = metric.encode_mesh(['a.obj', 'b.obj'])
similarity = embeddings[0] @ embeddings[1]
print(f"相似度: {similarity.item():.4f}")

# 计算点云-图像相似度
pc_embed = metric.encode_pc(point_cloud)      # [B, N, 6] -> [B, D]
img_embed = metric.encode_image(image_tensor) # [B, 3, H, W] -> [B, D]
similarity = metric.compute(point_cloud, image_tensor)
```

---

## 公共工具

### load_pc

从 mesh 文件加载归一化点云：

```python
from metrics.common import load_pc

# 仅坐标
pc = load_pc('model.obj', npoints=10000, use_color=False)  # [N, 3]

# 坐标 + 颜色
pc = load_pc('model.glb', npoints=10000, use_color=True)   # [N, 6]
```

支持格式：`.obj`, `.ply`, `.glb`, `.stl` 等

### ModelImagePairDataset

点云-图像配对数据集：

```python
from metrics.common import ModelImagePairDataset, create_dataloader

# 数据格式 (data.txt)，路径相对于 txt 文件所在目录：
# models/chair.obj,images/chair.png
# models/table.glb,images/table.jpg

dataloader = create_dataloader(
    data_path='data.txt',
    preprocess=metric.preprocess,
    batch_size=4,
)
```

---

## 目录结构

```
metrics/
├── __init__.py              # 统一入口 + create_metric 工厂函数
├── base.py                  # 抽象基类
├── common/                  # 公共工具
│   ├── pointcloud.py        # load_pc, normalize_pc
│   ├── mesh.py              # load_mesh (PyTorch3D)
│   └── dataset.py           # ModelImagePairDataset
├── chamfer/                 # Chamfer Distance
│   ├── pointcloud_cd.py     # 标准点云 CD
│   └── visible_surface_cd.py # 可见表面 CD (New!)
├── mesh_distance/           # Mesh Distance
│   └── metric.py
├── ulip2/                   # ULIP2 相似度
│   ├── metric.py
│   └── models/
└── uni3d/                   # Uni3D 相似度
    ├── metric.py
    └── models/
```

---

## API 参考

### 基类

```python
# 几何距离指标基类
class PointCloudMetric:
    def compute(pc1, pc2) -> Tensor
    def compute_from_mesh(path1, path2, npoints=10000) -> Tensor

# 多模态相似度指标基类
class MultimodalMetric:
    def encode_pc(pc) -> Tensor
    def encode_image(image) -> Tensor
    def encode_mesh(mesh_paths: List[str]) -> Tensor
    def compute(pc, image) -> Tensor
    def evaluate_dataset(dataloader, return_details=False) -> dict
    
    @property preprocess      # 图像预处理函数
    @property npoints -> int  # 需要的点云数量
    @property use_color -> bool
```

### 工厂函数

```python
from metrics import create_metric

cd = create_metric('chamfer')
md = create_metric('mesh_distance')
ulip = create_metric('ulip2', model_type='10k')
uni3d = create_metric('uni3d')  # 需要手动调用 from_pretrained
```

---

## License

- ULIP2: BSD-3-Clause License
- Uni3D: Apache-2.0 License
