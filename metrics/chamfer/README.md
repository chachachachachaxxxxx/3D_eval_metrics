# Chamfer Distance

计算两个点云之间的双向最近点平均距离。

## 1. 标准 Chamfer Distance

计算从 mesh 表面均匀采样点云的 CD。

```python
from metrics import ChamferDistance

cd = ChamferDistance(device='cuda')

# 从 mesh 文件计算
dist = cd.compute_from_mesh('a.obj', 'b.obj', npoints=10000)

# 从点云张量计算
dist = cd.compute(pc1, pc2)  # pc: [N, 3] 或 [B, N, 3]

# 分别获取双向距离
d1, d2 = cd.compute_bidirectional(pc1, pc2)
```

## 2. 可见外表面 CD (Visible Surface CD)

**目的**: 评估“外壳（outer shell）”质量，忽略内部不可见结构。

**原理**:
1. 100 个均匀视角渲染 Depth Map
2. 反投影为稠密点云
3. 采样 1,000,000 点
4. 计算 CD 和 F-score (@ 1e-6)

```python
from metrics import VisibleSurfaceCD

# 初始化
vcd = VisibleSurfaceCD(
    device='cuda',
    num_views=100,      # 默认 100 个视角
    image_size=224,     # 渲染分辨率
    f_score_threshold=1e-6
)

# 计算 (自动执行渲染+反投影+计算)
result = vcd.compute_from_mesh('a.obj', 'b.obj', npoints=1000000)

print(f"CD: {result['CD']:.6f}")
print(f"F-score: {result['F-score']:.6f}")
```

### 返回值

```python
{
    'CD': float,      # 平均平方距离 (L2 Chamfer)
    'F-score': float, # 2 * P * R / (P + R)
    'precision': float,
    'recall': float
}
```

## 依赖

VisibleSurfaceCD 需要 `pytorch3d` 的渲染功能：

- `FoVPerspectiveCameras`
- `MeshRasterizer`
