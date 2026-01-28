"""Visible Surface Chamfer Distance 指标"""

import torch
import numpy as np
from pytorch3d.structures import Meshes
from pytorch3d.renderer import (
    FoVPerspectiveCameras, 
    RasterizationSettings, 
    MeshRasterizer, 
    look_at_view_transform
)
from pytorch3d.loss import chamfer_distance
from ..base import PointCloudMetric
from ..common.mesh import load_mesh

class VisibleSurfaceCD(PointCloudMetric):
    """
    可见外表面 Chamfer Distance 指标
    
    基于多视角深度图反投影的点云计算 CD 和 F-score。
    
    流程:
    1. 100 个均匀视角渲染深度图
    2. 反投影为点云 (仅可视表面)
    3. 采样到 npoints (默认 1,000,000)
    4. 计算 Chamfer Distance 和 F-score
    """
    
    def __init__(self, device: str = None, num_views: int = 100, image_size: int = 224, f_score_threshold: float = 1e-6):
        super().__init__(device)
        self.num_views = num_views
        self.image_size = image_size
        self.f_score_threshold = f_score_threshold
        self.cameras = None
        self.rasterizer = None
        self.dist_scale = 2.0
        self.z_near = 0.1
        self.z_far = 10.0
        
    def _init_renderer(self):
        """初始化 PyTorch3D 渲染器 (延迟初始化)"""
        if self.rasterizer is not None:
            return

        # 1. 生成均匀分布的相机视角 (斐波那契球面采样)
        elev, azim = self._fibonacci_sphere_sampling(self.num_views)
        R, T = look_at_view_transform(dist=2.0, elev=elev, azim=azim) # dist=2.0 确保单位球物体在视野内
        
        # 2. 创建相机
        # 设置合适的裁剪平面：znear 设为 0.1（避免物体被裁剪），zfar 保持默认 100.0
        self.cameras = FoVPerspectiveCameras(device=self.device, R=R, T=T, znear=self.z_near, zfar=self.z_far)
        
        # 3. 创建光栅化器
        raster_settings = RasterizationSettings(
            image_size=self.image_size, 
            blur_radius=0.0, 
            faces_per_pixel=1,
            bin_size=None  # 自动选择
        )
        self.rasterizer = MeshRasterizer(
            cameras=self.cameras, 
            raster_settings=raster_settings
        )

    def _fibonacci_sphere_sampling(self, num_samples):
        """斐波那契球面采样，生成均匀分布的视角"""
        points = []
        phi = np.pi * (3. - np.sqrt(5.))  # golden angle
        
        for i in range(num_samples):
            y = 1 - (i / float(num_samples - 1)) * 2  # y goes from 1 to -1
            radius = np.sqrt(1 - y * y)
            theta = phi * i
            x = np.cos(theta) * radius
            z = np.sin(theta) * radius
            points.append([x, y, z])
            
        points = np.array(points)
        
        # 转换为 elev, azim
        # y 是 up 轴 (PyTorch3D 默认 +Y up, -Z forward)
        # 这里假设 points 是 (x, y, z) 在单位球上
        # elev: 仰角 [-90, 90], azim: 方位角 [0, 360]
        
        # 简单转换: 
        # elev = arcsin(y)
        # azim = arctan2(x, z)
        
        elev = np.degrees(np.arcsin(points[:, 1]))
        azim = np.degrees(np.arctan2(points[:, 0], points[:, 2]))
        
        return torch.tensor(elev, dtype=torch.float32), torch.tensor(azim, dtype=torch.float32)

    def get_visible_point_cloud(self, mesh: Meshes, npoints: int = 1000000) -> torch.Tensor:
        """
        从 mesh 获取可视表面点云
        
        Args:
            mesh: PyTorch3D Meshes 对象
            npoints: 目标点数
            
        Returns:
            [N, 3] 点云张量
        """
        self._init_renderer()
        
        # 扩展 mesh 以匹配视角数量 (batch rendering)
        # 注意：如果显存不足，这里需要分批处理
        # 这里为了简单，假设显存足够或 num_views 不大。
        # 实际生产中应循环渲染。
        
        all_points = []
        
        # 分批渲染以节省显存
        batch_size = 10 
        num_batches = (self.num_views + batch_size - 1) // batch_size
        
        mesh = mesh.to(self.device)
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, self.num_views)
            current_batch_size = end_idx - start_idx
            
            # 切片相机
            # FoVPerspectiveCameras 支持切片吗？通常不支持直接切片，需要重新构建或索引
            # 更简单的方法是：为每个 batch 构建一个新的 Cameras 对象
            
            # 使用之前的 R, T 切片
            # 这里为了性能，我们重新获取 R, T
            elev, azim = self._fibonacci_sphere_sampling(self.num_views)
            R, T = look_at_view_transform(dist=self.dist_scale, elev=elev, azim=azim)
            
            R_batch = R[start_idx:end_idx].to(self.device)
            T_batch = T[start_idx:end_idx].to(self.device)
            
            cameras_batch = FoVPerspectiveCameras(device=self.device, R=R_batch, T=T_batch)
            
            # 扩展 mesh
            meshes_batch = mesh.extend(current_batch_size)
            
            # 渲染深度图
            fragments = self.rasterizer(meshes_batch, cameras=cameras_batch)
            depth_map = fragments.zbuf[..., 0]  # [B, H, W]
            
            # 保存一下深度图 (调试用)
            # import torchvision
            # for b, map in enumerate(depth_map):
            #     # 深度图是单通道，需要添加通道维度 [H, W] -> [1, H, W]
            #     depth_img = map.unsqueeze(0)  # 添加通道维度
            #     depth_img = -depth_img / (self.dist_scale + 1.0) + 1.0
            #     depth_img[depth_img > 1] = 0.0
            #     torchvision.utils.save_image(depth_img, f"temp/depth_map_batch_{i}_view_{b}.png")

            # 反投影
            # 获取 NDC 坐标
            H, W = self.image_size, self.image_size
            
            # 创建像素网格
            y, x = torch.meshgrid(
                torch.linspace(-1, 1, H, device=self.device),
                torch.linspace(-1, 1, W, device=self.device),
                indexing='ij'
            ) # PyTorch3D NDC: +Y up, +X left? No, +X left, +Y up.
            # PyTorch3D screen space:
            # +X left, +Y up (if using standard PyTorch3D convention)
            # wait, let's use unproject_points
            
            # Flatten
            x_flat = x.reshape(-1)
            y_flat = y.reshape(-1)
            depth_flat = depth_map.reshape(current_batch_size, -1)
            
            # 过滤无效深度 (背景通常是 -1 或远平面)
            # PyTorch3D zbuf 背景值默认是 -1
            valid_mask = depth_flat > 0
            
            # 对每个视角反投影
            for b in range(current_batch_size):
                valid = valid_mask[b]
                if not valid.any():
                    continue
                    
                z = depth_flat[b][valid]
                x_v = x_flat[valid]
                y_v = y_flat[valid]
                
                # 组合成 NDC 坐标 [N, 3] (x, y, depth)
                # 注意：PyTorch3D 的 unproject 需要 xy 也是 depth 对应的 scale？
                # 文档：unproject_points(xy_depth, world_coordinates=True, ...)
                # xy_depth: (N, 3) 
                
                # 这里 xy 是 NDC (-1, 1)，z 是 view space depth 还是 NDC depth?
                # fragments.zbuf 返回的是 NDC depth 还是 view depth?
                # PyTorch3D rasterizer returns z-buffer value. 
                # For FoVPerspectiveCameras, it is typically z value in view coordinates (positive).
                
                xy_depth = torch.stack([x_v, y_v, z], dim=1)
                
                # 反投影到世界坐标
                # unproject_points 需要 cameras[b]
                # cameras_batch 是一个 batch 的相机，无法直接索引单个
                # 但 unproject_points 支持 batch 输入
                
                # 构造单目相机用于反投影
                cam = FoVPerspectiveCameras(
                    device=self.device, 
                    R=R_batch[b:b+1], 
                    T=T_batch[b:b+1]
                )
                
                world_points = cam.unproject_points(
                    xy_depth.unsqueeze(0), 
                    world_coordinates=True, 
                    from_ndc=True
                ) # [1, N, 3]
                
                all_points.append(world_points.squeeze(0))

        if not all_points:
            return torch.zeros((0, 3), device=self.device)
            
        # 合并所有点
        all_points = torch.cat(all_points, dim=0)
        
        # 随机采样到 npoints
        if all_points.shape[0] > npoints:
            torch.random.manual_seed(42)
            perm = torch.randperm(all_points.shape[0], device=self.device)
            all_points = all_points[perm[:npoints]]
            
        return all_points

    def compute(self, pc1, pc2, **kwargs) -> torch.Tensor:
        """不支持直接输入点云，因为需要从 Mesh 渲染"""
        raise NotImplementedError("VisibleSurfaceCD requires mesh input. Use compute_from_mesh().")

    def compute_from_mesh(self, path1: str, path2: str, npoints: int = 1000000) -> dict:
        """
        计算可视表面 CD 和 F-score
        
        Args:
            path1: Mesh 1 路径
            path2: Mesh 2 路径
            npoints: 采样点数 (协议要求 1,000,000)
            
        Returns:
            dict: {
                'CD': float,      # L2 Chamfer Distance
                'F-score': float, # F-score @ threshold
                'precision': float,
                'recall': float
            }
        """
        # 加载 Mesh
        mesh1 = load_mesh(path1, self.device)
        mesh2 = load_mesh(path2, self.device)
        
        # 获取可视表面点云
        pc1 = self.get_visible_point_cloud(mesh1, npoints)
        pc2 = self.get_visible_point_cloud(mesh2, npoints)
        
        if pc1.shape[0] == 0 or pc2.shape[0] == 0:
            return {'CD': float('inf'), 'F-score': 0.0}
            
        # 计算 Chamfer Distance (L2 平方)
        # 需要逐点距离以计算 F-score
        # chamfer_distance 在 point_reduction=None 时返回 (dist1, dist2, idx1, idx2)
        # dist1: pc1 中每点到 pc2 的最近距离平方
        # dist2: pc2 中每点到 pc1 的最近距离平方
        from pytorch3d.loss import chamfer_distance
        dist1, dist2 = chamfer_distance(
            pc1.unsqueeze(0), 
            pc2.unsqueeze(0), 
            batch_reduction=None, 
            point_reduction=None
        )[0]

        # CD L2 (平方距离)：标准定义为双向均值的和
        cd_l2 = dist1.mean() + dist2.mean()
        
        # F-score
        # Precision: p1 中距离 < 阈值的点的占比
        # Recall: p2 中距离 < 阈值的点的占比
        # PyTorch3D 返回的是平方距离，故与 threshold^2 比较
        thresh_sq = self.f_score_threshold ** 2
        
        precision = (dist1 < thresh_sq).float().mean()
        recall = (dist2 < thresh_sq).float().mean()
        
        print(f"Precision: {precision.item()}, Recall: {recall}")

        f_score = torch.tensor(0.0, device=self.device)
        if precision + recall > 0:
            f_score = 2 * precision * recall / (precision + recall)
            
        return {
            'CD': cd_l2.item(),
            'F-score': f_score.item(),
            'precision': precision.item(),
            'recall': recall.item()
        }
