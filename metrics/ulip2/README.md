# ULIP2 Metric

基于 ULIP-2 的点云-图像相似度计算。

## 模型选项

| 模型 | 点数 | 输入 | 图像编码器 | 说明 |
|------|------|------|------------|------|
| `8k` | 8192 | xyz | SLIP ViT-B | 轻量级 |
| `10k` | 10000 | xyz+rgb | OpenCLIP ViT-bigG-14 | 精度更高 (推荐) |

## 使用

```python
from metrics import ULIP2Metric
from PIL import Image

# 初始化（首次自动下载权重）
metric = ULIP2Metric(model_type='10k')

# 从 mesh 编码
embeddings = metric.encode_mesh(['a.obj', 'b.obj'])
similarity = (embeddings[0] @ embeddings[1]).item()

# 计算点云-图像相似度
from metrics.common import load_pc
pc = load_pc('model.obj', npoints=metric.npoints, use_color=metric.use_color)
image = Image.open('image.png')
sim = metric.compute(pc, image)

# 分别获取特征
pc_feat = metric.encode_pc(pc)        # [B, 1280]
img_feat = metric.encode_image(image) # [B, 1280]
```

## 批量评估

```python
from metrics.common import create_dataloader

dataloader = create_dataloader(
    data_path='data.txt',  # 每行: model_path,image_path
    preprocess=metric.preprocess,
    batch_size=4,
    npoints=metric.npoints,
    use_color=metric.use_color,
)

result = metric.evaluate_dataset(dataloader, return_details=True)
print(f"平均相似度: {result['mean_similarity']:.4f}")
```

## API

```python
class ULIP2Metric(MultimodalMetric):
    def __init__(model_type='10k', device=None)
    
    @property npoints -> int      # 8192 或 10000
    @property use_color -> bool   # False 或 True
    @property preprocess          # 图像预处理函数
    
    def encode_pc(pc) -> Tensor           # [B,N,C] -> [B,D]
    def encode_image(image) -> Tensor     # PIL/Tensor -> [B,D]
    def encode_mesh(paths: List[str]) -> Tensor
    def compute(pc, image) -> Tensor
    def evaluate_dataset(dataloader, return_details=False) -> dict
```

## License

BSD-3-Clause License (基于 ULIP 项目)
