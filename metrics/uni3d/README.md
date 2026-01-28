# Uni3D Metric

基于 [BAAI/Uni3D](https://huggingface.co/BAAI/Uni3D) 的点云-图像相似度计算。

## 模型选项

| 模型 | 点云编码器 | 图像编码器 | Embedding 维度 |
|------|------------|------------|----------------|
| `uni3d-g` | EVA-Giant | EVA02-E-14-plus | 1024 |
| `uni3d-b` | EVA-Base | EVA02-E-14-plus | 512 |

## 使用

```python
from metrics import Uni3DMetric

# 自动下载权重（推荐）
metric = Uni3DMetric.from_pretrained('uni3d-g')

# 或指定本地权重
metric = Uni3DMetric(model_name='uni3d-g', ckpt_path='/path/to/model.pt')

# 从 mesh 编码
embeddings = metric.encode_mesh(['a.obj', 'b.obj'])
similarity = (embeddings[0] @ embeddings[1]).item()

# 计算点云-图像相似度
pc_embed = metric.encode_pc(point_cloud)      # [B, N, 6] -> [B, D]
img_embed = metric.encode_image(image_tensor) # [B, 3, H, W] -> [B, D]
similarity = metric.compute(point_cloud, image_tensor)
```

## 批量评估

```python
from metrics.common import create_dataloader

dataloader = create_dataloader(
    data_path='data.txt',  # 每行: model_path,image_path
    preprocess=metric.preprocess,
    batch_size=4,
)

result = metric.evaluate_dataset(dataloader, return_details=True)
print(f"平均相似度: {result['mean_similarity']:.4f}")
```

## API

```python
class Uni3DMetric(MultimodalMetric):
    def __init__(model_name='uni3d-g', ckpt_path=None, device=None)
    
    @classmethod
    def from_pretrained(model_name='uni3d-g', cache_dir=None, device=None)
    
    @property npoints -> int      # 10000
    @property use_color -> bool   # True
    @property preprocess          # 图像预处理函数
    
    def encode_pc(pc) -> Tensor           # [B,N,6] -> [B,D]
    def encode_image(image) -> Tensor     # Tensor -> [B,D]
    def encode_mesh(paths: List[str]) -> Tensor
    def compute(pc, image) -> Tensor
    def evaluate_dataset(dataloader, return_details=False) -> dict
```

## 依赖

```bash
pip install torch open_clip_torch timm huggingface_hub
# CUDA 扩展（必需）
pip install "pointnet2_ops @ git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"
```

## License

Apache-2.0 License
