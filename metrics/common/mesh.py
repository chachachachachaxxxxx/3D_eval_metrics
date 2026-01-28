"""网格加载和处理工具"""

import torch
import trimesh
from pytorch3d.structures import Meshes


def load_mesh(path: str, device: str = 'cuda') -> Meshes:
    """
    加载 mesh 并转为 PyTorch3D Meshes（归一化到单位球）
    
    Args:
        path: mesh 文件路径
        device: 计算设备
        
    Returns:
        PyTorch3D Meshes 对象
    """
    mesh = trimesh.load(path, force='mesh')
    
    verts = torch.tensor(mesh.vertices, dtype=torch.float32)
    faces = torch.tensor(mesh.faces, dtype=torch.int64)
    
    # 归一化到单位球
    verts = verts - verts.mean(dim=0)
    max_dist = verts.norm(dim=1).max()
    if max_dist > 0:
        verts = verts / max_dist
    
    return Meshes(verts=[verts.to(device)], faces=[faces.to(device)])
