# Mesh Distance

计算两个网格之间的双向点面平均距离。

公式: `D = (point_face(pc1→mesh2) + point_face(pc2→mesh1)) / 2`

## 使用

```python
from metrics import MeshDistance

md = MeshDistance(device='cuda')

# 从 mesh 文件计算
dist = md.compute_from_mesh('a.obj', 'b.obj', npoints=10000)
print(f"Mesh Distance: {dist.item():.6f}")
```

## API

```python
class MeshDistance(PointCloudMetric):
    def __init__(device='cuda', min_triangle_area=5e-3)
    
    def compute_from_mesh(path1, path2, npoints=10000) -> Tensor
```

## 依赖

- `pytorch3d`: 用于点面距离计算
- `trimesh`: 用于 mesh 加载和点云采样
