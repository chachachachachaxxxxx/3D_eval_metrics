"""Mesh Distance 网格点面距离指标"""

import torch
from pytorch3d.loss.point_mesh_distance import point_face_distance
from ..base import PointCloudMetric
from ..common.mesh import load_mesh
from ..common.pointcloud import load_pc

_DEFAULT_MIN_TRIANGLE_AREA = 5e-3


class MeshDistance(PointCloudMetric):
    """
    Mesh Distance 网格点面距离指标
    
    计算两个网格之间的双向点面平均距离:
    D = (point_face(pc1→mesh2) + point_face(pc2→mesh1)) / 2
    
    Example:
        >>> md = MeshDistance()
        >>> dist = md.compute_from_mesh('a.obj', 'b.obj')
    """
    
    def __init__(self, device: str = None, min_triangle_area: float = _DEFAULT_MIN_TRIANGLE_AREA):
        super().__init__(device)
        self.min_triangle_area = min_triangle_area
    
    def compute(self, pc1: torch.Tensor, pc2: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        计算两个点云之间的距离 (需要配合 mesh 使用)
        
        注意: 此方法需要 mesh 信息，建议使用 compute_from_mesh
        """
        raise NotImplementedError("MeshDistance requires mesh information. Use compute_from_mesh() instead.")
    
    def compute_from_mesh(self, path1: str, path2: str, npoints: int = 10000) -> torch.Tensor:
        """
        计算两个 mesh 之间的双向点面距离
        
        Args:
            path1: 第一个 mesh 文件路径
            path2: 第二个 mesh 文件路径
            npoints: 采样点数
            
        Returns:
            双向平均距离 (标量)
        """
        # 加载 mesh 和采样点云
        mesh1 = load_mesh(path1, self.device)
        mesh2 = load_mesh(path2, self.device)
        pc1 = load_pc(path1, npoints).to(self.device)
        pc2 = load_pc(path2, npoints).to(self.device)
        
        # 计算双向距离
        dist1 = self._point_mesh_distance(pc1, mesh2)
        dist2 = self._point_mesh_distance(pc2, mesh1)
        
        return (dist1 + dist2) / 2
    
    def _point_mesh_distance(self, points: torch.Tensor, mesh) -> torch.Tensor:
        """
        计算点云到 mesh 的点面距离
        
        Args:
            points: 点云 [N, 3]
            mesh: PyTorch3D Meshes 对象
            
        Returns:
            平均距离
        """
        verts_packed = mesh.verts_packed()
        faces_packed = mesh.faces_packed()
        tris = verts_packed[faces_packed]  # (T, 3, 3)
        
        points_first_idx = torch.tensor([0], dtype=torch.int64, device=points.device)
        tris_first_idx = torch.tensor([0], dtype=torch.int64, device=points.device)
        
        num_points = points.shape[0]
        
        point_to_face = point_face_distance(
            points, points_first_idx, tris, tris_first_idx, num_points
        )
        
        return point_to_face.mean()
