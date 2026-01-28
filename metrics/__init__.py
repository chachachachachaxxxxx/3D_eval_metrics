"""
Evaluation Metrics - 统一的 3D 评估指标库

支持的指标:
- ChamferDistance: 点云 Chamfer 距离
- VisibleSurfaceCD: 可见外表面 Chamfer 距离 + F-score
- MeshDistance: 网格点面距离  
- ULIP2Metric: ULIP2 点云-图像相似度
- Uni3DMetric: Uni3D 点云-图像相似度

使用示例:
    >>> from metrics import ChamferDistance, create_metric
    >>> cd = ChamferDistance()
    >>> dist = cd.compute_from_mesh('a.obj', 'b.obj')
    
    >>> metric = create_metric('ulip2', model_type='10k')
    >>> sim = metric.compute(pc_tensor, image)
"""

from .chamfer import ChamferDistance, VisibleSurfaceCD
from .mesh_distance import MeshDistance
from .ulip2 import ULIP2Metric
from .uni3d import Uni3DMetric

__version__ = "0.2.1"
__all__ = ['ChamferDistance', 'VisibleSurfaceCD', 'MeshDistance', 'ULIP2Metric', 'Uni3DMetric', 'create_metric']


def create_metric(name: str, **kwargs):
    """
    工厂函数 - 创建指标实例
    
    Args:
        name: 指标名称
            - 'chamfer': Chamfer Distance
            - 'visible_chamfer': Visible Surface Chamfer Distance
            - 'mesh_distance': Mesh Distance
            - 'ulip2': ULIP2 相似度
            - 'uni3d': Uni3D 相似度
        **kwargs: 传递给指标构造函数的参数
    
    Returns:
        指标实例
    """
    metrics = {
        'chamfer': ChamferDistance,
        'visible_chamfer': VisibleSurfaceCD,
        'mesh_distance': MeshDistance,
        'ulip2': ULIP2Metric,
        'uni3d': Uni3DMetric,
    }
    if name not in metrics:
        raise ValueError(f"Unknown metric: {name}. Available: {list(metrics.keys())}")
    return metrics[name](**kwargs)
