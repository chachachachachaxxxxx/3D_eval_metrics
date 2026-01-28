"""ULIP2 点云-图像相似度指标"""

import torch
import torch.nn.functional as F
import timm
import open_clip
from easydict import EasyDict
from torchvision import transforms
from tqdm import tqdm

from ..base import MultimodalMetric
from ..common.pointcloud import load_pc
from .models import PointTransformer, PointTransformer_Colored, ULIP_WITH_IMAGE, ULIP2_WITH_OPENCLIP

# 模型配置
CONFIGS = {
    '8k': {
        'yaml_content': {
            'model': {
                'NAME': 'PointTransformer',
                'trans_dim': 384, 'depth': 12, 'drop_path_rate': 0.1,
                'cls_dim': 40, 'num_heads': 6, 'group_size': 32,
                'num_group': 512, 'encoder_dims': 256
            }
        },
        'hf_filename': "ULIP-2/pretrained_models/ULIP-2-PointBERT-8k-xyz-pc-slip_vit_b-objaverse-pretrained.pt",
        'npoints': 8192, 'use_color': False
    },
    '10k': {
        'yaml_content': {
            'model': {
                'NAME': 'PointTransformer',
                'trans_dim': 384, 'depth': 18, 'drop_path_rate': 0.1,
                'cls_dim': 40, 'num_heads': 6, 'group_size': 32,
                'num_group': 512, 'encoder_dims': 256
            }
        },
        'hf_filename': "ULIP-2/pretrained_models/ULIP-2-PointBERT-10k-xyzrgb-pc-vit_g-objaverse_shapenet-pretrained.pt",
        'npoints': 10000, 'use_color': True
    }
}


class ULIP2Metric(MultimodalMetric):
    """
    ULIP2 点云-图像相似度计算器
    
    Args:
        model_type: '8k' 或 '10k'
            - '8k': 8192点，仅xyz，使用SLIP ViT-B
            - '10k': 10000点，xyz+rgb，使用OpenCLIP ViT-bigG-14 (推荐)
        device: 计算设备，默认自动选择
    
    Example:
        >>> metric = ULIP2Metric(model_type='10k')
        >>> sim = metric.compute(pc_tensor, image)
        >>> print(f"相似度: {sim.item():.4f}")
    """
    
    def __init__(self, model_type: str = '10k', device: str = None):
        super().__init__(device)
        self.model_type = model_type
        self.config = CONFIGS[model_type]
        self.model, self._preprocess = self._load_model()

    def _load_model(self):
        args = EasyDict({'evaluate_3d': True})
        cfg = EasyDict(self.config['yaml_content'])
        
        if self.model_type == '8k':
            vision = timm.create_model('vit_base_patch16_224', num_classes=0)
            enc = PointTransformer(cfg.model, args=args)
            model = ULIP_WITH_IMAGE(
                embed_dim=512, vision_width=768, point_encoder=enc, vision_model=vision,
                context_length=77, vocab_size=49408, transformer_width=512,
                transformer_heads=8, transformer_layers=12, pc_feat_dims=768
            )
            preprocess = transforms.Compose([
                transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                transforms.Normalize((0.481, 0.457, 0.408), (0.268, 0.261, 0.275))
            ])
        else:
            vision, _, preprocess = open_clip.create_model_and_transforms('ViT-bigG-14', pretrained='laion2b_s39b_b160k')
            enc = PointTransformer_Colored(cfg.model, args=args)
            model = ULIP2_WITH_OPENCLIP(open_clip_model=vision, point_encoder=enc, pc_feat_dims=768)
        
        # 从 HuggingFace 下载权重
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id="SFXX/ulip", filename=self.config['hf_filename'], repo_type='dataset')
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        state = {k.replace("module.", ""): v for k, v in state.get('state_dict', state).items()}
        model.load_state_dict(state, strict=False)
        
        return model.to(self.device).eval(), preprocess

    @property
    def preprocess(self):
        """图像预处理函数"""
        return self._preprocess
    
    @property
    def npoints(self) -> int:
        """模型需要的点云数量"""
        return self.config['npoints']
    
    @property
    def use_color(self) -> bool:
        """模型是否需要颜色信息"""
        return self.config['use_color']

    @torch.no_grad()
    def encode_image(self, image) -> torch.Tensor:
        """编码图像，返回归一化特征"""
        if not isinstance(image, torch.Tensor):
            image = self._preprocess(image).unsqueeze(0)
        feat = self.model.encode_image(image.to(self.device))
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def encode_pc(self, pc: torch.Tensor) -> torch.Tensor:
        """编码点云，返回归一化特征"""
        if pc.dim() == 2:
            pc = pc.unsqueeze(0)
        feat = self.model.encode_pc(pc.to(self.device))
        return F.normalize(feat, dim=-1)

    def evaluate_dataset(self, dataloader, return_details: bool = False) -> dict:
        """
        在数据集上评估
        
        Args:
            dataloader: DataLoader，返回 (pc, image, ...) 元组
            return_details: 是否返回每个样本的详细结果
            
        Returns:
            dict: {'mean_similarity': float, 'num_samples': int, 'details': list}
        """
        similarities = []
        details = []

        for batch in tqdm(dataloader, desc='Evaluating'):
            pc, image = batch[0], batch[1]
            pc_embed = self.encode_pc(pc)
            image_embed = self.encode_image(image)

            for i in range(pc_embed.shape[0]):
                sim = (pc_embed[i] @ image_embed[i]).item()
                similarities.append(sim)

                if return_details:
                    details.append({
                        'model_path': batch[2][i] if isinstance(batch[2], (list, tuple)) else batch[2],
                        'image_path': batch[3][i] if isinstance(batch[3], (list, tuple)) else batch[3],
                        'similarity': sim,
                    })

        result = {
            'mean_similarity': sum(similarities) / len(similarities) if similarities else 0,
            'num_samples': len(similarities),
        }
        if return_details:
            result['details'] = details
        return result

    def evaluate_model_model_pair(self, dataloader, return_details: bool = False) -> dict:
        """
        在模型-模型配对数据集上评估
        
        Args:
            dataloader: DataLoader，返回 (pc1, pc2, ...) 元组
            return_details: 是否返回每个样本的详细结果
            
        Returns:
            dict: {'mean_similarity': float, 'num_samples': int, 'details': list}
        """
        similarities = []
        details = []

        for batch in tqdm(dataloader, desc='Evaluating'):
            pc1, pc2 = batch[0], batch[1]
            pc1_embed = self.encode_pc(pc1)
            pc2_embed = self.encode_pc(pc2)

            for i in range(pc1_embed.shape[0]):
                sim = (pc1_embed[i] @ pc2_embed[i]).item()
                similarities.append(sim)

                if return_details:
                    details.append({
                        'model1_path': batch[2][i] if isinstance(batch[2], (list, tuple)) else batch[2],
                        'model2_path': batch[3][i] if isinstance(batch[3], (list, tuple)) else batch[3],
                        'similarity': sim,
                    })

        result = {
            'mean_similarity': sum(similarities) / len(similarities) if similarities else 0,
            'num_samples': len(similarities),
        }
        if return_details:
            result['details'] = details
        return result