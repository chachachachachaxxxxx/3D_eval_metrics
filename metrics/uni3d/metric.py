"""Uni3D 点云-图像相似度指标"""

import os
from types import SimpleNamespace

import torch
from tqdm import tqdm

from ..base import MultimodalMetric
from ..common.pointcloud import load_pc
from .models import create_uni3d


class Uni3DMetric(MultimodalMetric):
    """
    Uni3D 点云-图像相似度指标
    
    Args:
        model_name: 'uni3d-g' 或 'uni3d-b'
        ckpt_path: checkpoint 路径
        device: torch device
    
    Example:
        >>> metric = Uni3DMetric.from_pretrained('uni3d-g')
        >>> sim = metric.compute(pc_tensor, image)
    """

    MODEL_CONFIGS = {
        'uni3d-g': {
            'clip_model': 'EVA02-E-14-plus',
            'clip_pretrained': 'laion2b_s9b_b144k',
            'pc_model': 'eva_giant_patch14_560.m30m_ft_in22k_in1k',
            'pc_feat_dim': 1408,
            'embed_dim': 1024,
        },
        'uni3d-b': {
            'clip_model': 'EVA02-E-14-plus',
            'clip_pretrained': 'laion2b_s9b_b144k',
            'pc_model': 'eva02_base_patch14_448.mim_in22k_ft_in1k',
            'pc_feat_dim': 768,
            'embed_dim': 512,
        },
    }

    def __init__(self, model_name: str = 'uni3d-g', ckpt_path: str = None, device: str = None):
        super().__init__(device)
        self.model_name = model_name
        self.config = self.MODEL_CONFIGS.get(model_name, self.MODEL_CONFIGS['uni3d-g'])

        self._load_clip()
        self._load_uni3d(ckpt_path)

    @classmethod
    def from_pretrained(cls, model_name: str = 'uni3d-g', cache_dir: str = None, device: str = None):
        """从 Hugging Face Hub 自动下载权重"""
        from huggingface_hub import hf_hub_download

        ckpt_path = hf_hub_download(
            repo_id='BAAI/Uni3D',
            filename=f'modelzoo/{model_name}/model.pt',
            cache_dir=cache_dir,
        )
        return cls(model_name=model_name, ckpt_path=ckpt_path, device=device)

    def _load_clip(self):
        """加载 CLIP 模型"""
        import open_clip

        self.clip_model, _, self._preprocess = open_clip.create_model_and_transforms(
            self.config['clip_model'],
            pretrained=self.config['clip_pretrained'],
        )
        self.clip_model = self.clip_model.to(self.device).eval()

    def _load_uni3d(self, ckpt_path: str):
        """加载 Uni3D 模型"""
        args = SimpleNamespace(
            pc_model=self.config['pc_model'],
            embed_dim=self.config['embed_dim'],
            pc_feat_dim=self.config['pc_feat_dim'],
            pc_encoder_dim=512,
            group_size=64,
            num_group=512,
            patch_dropout=0.0,
            drop_path_rate=0.0,
            pretrained_pc='',
        )
        self.model = create_uni3d(args).to(self.device).eval()

        if ckpt_path and os.path.exists(ckpt_path):
            print(f"Loading checkpoint: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location='cpu')
            state_dict = ckpt.get('module', ckpt)
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.model.load_state_dict(state_dict, strict=False)
        else:
            print("Warning: No checkpoint loaded, using random init.")

    @property
    def preprocess(self):
        """图像预处理函数"""
        return self._preprocess
    
    @property
    def npoints(self) -> int:
        """模型需要的点云数量"""
        return 10000
    
    @property
    def use_color(self) -> bool:
        """模型是否需要颜色信息"""
        return True

    @torch.no_grad()
    def encode_pc(self, pc: torch.Tensor) -> torch.Tensor:
        """
        编码点云
        
        Args:
            pc: Tensor [B, N, 6] 或 [N, 6] (xyz + rgb)
            
        Returns:
            归一化 embedding [B, D]
        """
        if pc.dim() == 2:
            pc = pc.unsqueeze(0)
        pc = pc.to(self.device)
        embed = self.model.encode_pc(pc)
        return embed / embed.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def encode_image(self, image) -> torch.Tensor:
        """
        编码图像
        
        Args:
            image: Tensor [B, 3, H, W] 或 [3, H, W]
            
        Returns:
            归一化 embedding [B, D]
        """
        if isinstance(image, torch.Tensor):
            if image.dim() == 3:
                image = image.unsqueeze(0)
        else:
            image = self._preprocess(image).unsqueeze(0)
        
        image = image.to(self.device)
        embed = self.clip_model.encode_image(image)
        return embed / embed.norm(dim=-1, keepdim=True)


    def _evaluate_common(self, dataloader, encode_funcs, detail_keys=None, return_details=False) -> dict:
        """通用的评估循环逻辑"""
        similarities = []
        details = []

        for batch in tqdm(dataloader, desc='Evaluating'):
            # 批量计算 embedding
            # zip 会自动截断到最短的长度，这里只取 batch 的前两个元素
            embeds = [func(data) for func, data in zip(encode_funcs, batch)]
            
            # 批量计算余弦相似度 (假设 embedding 已归一化)
            # [B, D] * [B, D] -> [B] -> list
            batch_sims = (embeds[0] * embeds[1]).sum(dim=-1).tolist()
            similarities.extend(batch_sims)

            if return_details and len(batch) > 2 and detail_keys:
                for i, sim in enumerate(batch_sims):
                    info = {'similarity': sim}
                    for idx, key in enumerate(detail_keys):
                        if idx + 2 < len(batch):
                            val = batch[idx + 2]
                            info[key] = val[i] if isinstance(val, (list, tuple)) else val
                    details.append(info)

        result = {
            'mean_similarity': sum(similarities) / len(similarities) if similarities else 0,
            'num_samples': len(similarities),
        }
        if return_details:
            result['details'] = details
        return result

    def evaluate_dataset(self, dataloader, return_details: bool = False) -> dict:
        """
        在数据集上评估 (点云-图像)
        
        Args:
            dataloader: DataLoader，返回 (pc, image, model_path, image_path)
            return_details: 是否返回每个样本的结果
            
        Returns:
            dict: {'mean_similarity': float, 'num_samples': int, 'details': list}
        """
        return self._evaluate_common(
            dataloader, 
            encode_funcs=[self.encode_pc, self.encode_image],
            detail_keys=['model_path', 'image_path'],
            return_details=return_details
        )

    def evaluate_model_model_pair(self, dataloader, return_details: bool = False) -> dict:
        """
        在模型-模型配对数据集上评估
        
        Args:
            dataloader: DataLoader，返回 (pc1, pc2, model1_path, model2_path)
            return_details: 是否返回每个样本的详细结果
            
        Returns:
            dict: {'mean_similarity': float, 'num_samples': int, 'details': list}
        """
        return self._evaluate_common(
            dataloader,
            encode_funcs=[self.encode_pc, self.encode_pc],
            detail_keys=['model1_path', 'model2_path'],
            return_details=return_details
        )