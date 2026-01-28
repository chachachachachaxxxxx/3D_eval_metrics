"""点云加载和处理工具"""

import numpy as np
import torch
import trimesh


def normalize_pc(points: np.ndarray) -> np.ndarray:
    """
    归一化点云到单位球
    
    Args:
        points: [N, 3] 点云坐标
        
    Returns:
        归一化后的点云
    """
    points = points - np.mean(points, axis=0)
    max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
    if max_dist > 0:
        points = points / max_dist
    return points


def load_pc(path: str, npoints: int = 10000, use_color: bool = False, seed: int = 42) -> torch.Tensor:
    """
    从 mesh 文件加载并采样点云
    
    Args:
        path: mesh 文件路径 (支持 obj, ply, glb 等)
        npoints: 采样点数
        use_color: 是否包含颜色 (True 返回 [N,6], False 返回 [N,3])
        seed: 随机种子，确保可复现
    
    Returns:
        [N, 3] 或 [N, 6] 的点云张量
    """
    np.random.seed(seed)
    
    mesh = trimesh.load(path, force='mesh')
    points, face_idx = trimesh.sample.sample_surface(mesh, npoints)
    points = normalize_pc(points)
    
    if use_color:
        # 尝试获取颜色
        if hasattr(mesh.visual, 'face_colors') and mesh.visual.face_colors is not None:
            colors = mesh.visual.face_colors[face_idx][:, :3] / 255.0
        else:
            colors = np.ones_like(points) * 0.4  # 默认灰色
        pc = np.concatenate([points, colors], axis=1)
    else:
        pc = points
    
    return torch.from_numpy(pc.astype(np.float32))


def load_pc_with_color(path: str, npoints: int = 10000, seed: int = 42) -> torch.Tensor:
    """
    加载带颜色的点云 (便捷函数)
    
    Args:
        path: mesh 文件路径
        npoints: 采样点数
        seed: 随机种子
        
    Returns:
        [N, 6] 的点云张量 (xyz + rgb)
    """
    return load_pc(path, npoints, use_color=True, seed=seed)


def load_pc_from_npz(path: str) -> torch.Tensor:
    """
    从 npz 文件加载点云
    
    Args:
        path: npz 文件路径，需包含 'surface' 键
        
    Returns:
        点云张量
    """
    data = np.load(path)
    return torch.from_numpy(data['surface']).float()