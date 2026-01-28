"""Chamfer Distance 点云距离指标"""

import torch
from pytorch3d.loss import chamfer_distance
from ..base import PointCloudMetric


class ChamferDistance(PointCloudMetric):
    """
    Chamfer Distance 点云距离指标
    
    计算两个点云之间的双向最近点平均距离
    
    Example:
        >>> cd = ChamferDistance()
        >>> dist = cd.compute(pc1, pc2)
        >>> dist = cd.compute_from_mesh('a.obj', 'b.obj')
    """
    
    def compute(self, pc1: torch.Tensor, pc2: torch.Tensor, point_reduction: str = 'mean') -> torch.Tensor:
        """
        计算两个点云之间的 Chamfer Distance
        
        Args:
            pc1: 点云1 [N, 3] 或 [B, N, 3]
            pc2: 点云2 [M, 3] 或 [B, M, 3]
            point_reduction: 点归约方式 ('mean', 'sum', None)
            
        Returns:
            距离值 (标量或 [B] 张量)
        """
        if pc1.dim() == 2:
            pc1 = pc1.unsqueeze(0)
        if pc2.dim() == 2:
            pc2 = pc2.unsqueeze(0)
        
        pc1 = pc1[..., :3].to(self.device)  # 只取 xyz
        pc2 = pc2[..., :3].to(self.device)
        
        dist, _ = chamfer_distance(
            pc1, pc2, 
            batch_reduction=None, 
            point_reduction=point_reduction
        )
        return dist.squeeze()
    
    def compute_bidirectional(self, pc1: torch.Tensor, pc2: torch.Tensor) -> tuple:
        """
        分别计算双向 Chamfer Distance
        
        Args:
            pc1: 点云1
            pc2: 点云2
            
        Returns:
            (pc1→pc2 距离, pc2→pc1 距离)
        """
        if pc1.dim() == 2:
            pc1 = pc1.unsqueeze(0)
        if pc2.dim() == 2:
            pc2 = pc2.unsqueeze(0)
        
        pc1 = pc1[..., :3].to(self.device)
        pc2 = pc2[..., :3].to(self.device)
        
        dists, _ = chamfer_distance(
            pc1, pc2, 
            batch_reduction=None, 
            point_reduction=None
        )
        return dists[0].mean(), dists[1].mean()
