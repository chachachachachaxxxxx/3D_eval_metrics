"""通用数据集定义"""

import os
from sympy.logic.boolalg import false
import torch
import torch.utils.data as data
from PIL import Image
from .pointcloud import load_pc


class ModelImagePairDataset(data.Dataset):
    """
    点云-图像配对数据集
    
    数据格式: txt 文件，每行 "model_path,image_path"
    路径相对于 txt 文件所在目录
    
    Example:
        >>> dataset = ModelImagePairDataset('data.txt', preprocess=metric.preprocess)
        >>> pc, image, model_path, image_path = dataset[0]
    """

    def __init__(self, data_path: str, preprocess=None, npoints: int = 10000, use_color: bool = True):
        """
        Args:
            data_path: txt 文件路径
            preprocess: 图像预处理函数 (来自 metric.preprocess)
            npoints: 采样点数
            use_color: 是否包含颜色信息
        """
        self.data_path = data_path
        self.base_path = os.path.dirname(data_path)
        self.npoints = npoints
        self.use_color = use_color
        self.preprocess = preprocess
        self.pairs = self._load_pairs()

    def _load_pairs(self):
        """从 txt 文件加载配对路径"""
        pairs = []
        with open(self.data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) >= 2:
                    pairs.append((parts[0].strip(), parts[1].strip()))
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        model_rel, image_rel = self.pairs[index]
        model_path = os.path.join(self.base_path, model_rel)
        image_path = os.path.join(self.base_path, image_rel)

        pc = load_pc(model_path, self.npoints, self.use_color)
        image = Image.open(image_path).convert('RGB')
        
        if self.preprocess:
            image = self.preprocess(image)

        return pc, image, model_rel, image_rel

class ModelModelPairDataset(data.Dataset):
    """
    模型-模型配对数据集
    
    Args:
        data_path: txt 文件路径
    """
    def __init__(self, data_path: str, npoints: int = 10000, use_color: bool = True):
        self.data_path = data_path
        self.base_path = os.path.dirname(data_path)
        self.npoints = npoints
        self.use_color = use_color
        self.pairs = self._load_pairs()

    def _load_pairs(self):
        """从 txt 文件加载配对路径"""
        pairs = []
        with open(self.data_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(',')
                if len(parts) >= 2:
                    pairs.append((parts[0].strip(), parts[1].strip()))
        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        model1_rel, model2_rel = self.pairs[index]
        model1_path = os.path.join(self.base_path, model1_rel)
        model2_path = os.path.join(self.base_path, model2_rel)
        pc1 = load_pc(model1_path, self.npoints, self.use_color)
        pc2 = load_pc(model2_path, self.npoints, self.use_color)
        return pc1, pc2, model1_rel, model2_rel


def create_dataloader(name: str, batch_size: int = 1, num_workers: int = 0, **kwargs):
    """创建 DataLoader
    Args:
        name: 数据集名称
        batch_size: 批大小
        num_workers: 工作进程数
        **kwargs: 传递给数据集构造函数的参数
    Returns:
        DataLoader 实例
    """
    datasets = {
        'image_pair': ModelImagePairDataset,
        'model_pair': ModelModelPairDataset,
    }
    if name not in datasets:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(datasets.keys())}")
    dataset =datasets[name](**kwargs)
    return data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )