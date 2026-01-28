"""抽象基类定义"""

from abc import ABC, abstractmethod
from typing import Union, List
import torch


class BaseMetric(ABC):
    """所有指标的抽象基类"""
    
    def __init__(self, device: str = None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    @abstractmethod
    def compute(self, *args, **kwargs) -> Union[float, torch.Tensor]:
        """计算指标的核心方法"""
        pass


class PointCloudMetric(BaseMetric):
    """
    点云距离类指标基类 (CD, MD 等)
    
    用于计算两个点云/网格之间的几何距离
    """
    
    @abstractmethod
    def compute(self, input1, input2, **kwargs) -> torch.Tensor:
        """计算距离"""
        pass
    
    def compute_from_mesh(self, path1: str, path2: str, npoints: int = 10000) -> torch.Tensor:
        """
        从 mesh 文件计算距离
        
        Args:
            path1: 第一个 mesh 文件路径
            path2: 第二个 mesh 文件路径
            npoints: 采样点数
            
        Returns:
            距离值
        """
        from .common.pointcloud import load_pc
        pc1 = load_pc(path1, npoints).to(self.device)
        pc2 = load_pc(path2, npoints).to(self.device)
        return self.compute(pc1, pc2)


class MultimodalMetric(BaseMetric):
    """
    多模态相似度指标基类 (ULIP2, Uni3D 等)
    
    用于计算点云与图像之间的语义相似度
    """
    
    @property
    @abstractmethod
    def preprocess(self):
        """图像预处理函数"""
        pass
    
    @abstractmethod
    def encode_pc(self, pc: torch.Tensor) -> torch.Tensor:
        """编码点云，返回归一化特征"""
        pass
    
    @abstractmethod
    def encode_image(self, image) -> torch.Tensor:
        """编码图像，返回归一化特征"""
        pass
    
    def compute(self, pc: torch.Tensor, image) -> torch.Tensor:
        """
        计算点云-图像相似度
        
        Args:
            pc: 点云张量 [N, C] 或 [B, N, C]
            image: 图像 (PIL.Image 或 Tensor)
            
        Returns:
            相似度分数
        """
        pc_feat = self.encode_pc(pc)
        img_feat = self.encode_image(image)
        return (pc_feat @ img_feat.T).squeeze()
    
    def encode_mesh(self, mesh_paths: List[str]) -> torch.Tensor:
        """
        从 mesh 文件加载点云并编码
        
        Args:
            mesh_paths: mesh 文件路径列表
            
        Returns:
            编码后的特征 [B, D]
        """
        from .common.pointcloud import load_pc
        pc_batch = []
        for path in mesh_paths:
            pc = load_pc(path, npoints=self.npoints, use_color=self.use_color)
            pc_batch.append(pc)
        pc_batch = torch.stack(pc_batch, dim=0).to(self.device)
        return self.encode_pc(pc_batch)
    
    @property
    def npoints(self) -> int:
        """模型需要的点云数量"""
        return 10000
    
    @property
    def use_color(self) -> bool:
        """模型是否需要颜色信息"""
        return True
