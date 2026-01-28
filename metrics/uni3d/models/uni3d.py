"""Uni3D model definition."""
import numpy as np
import timm
import torch
from torch import nn

from .point_encoder import PointcloudEncoder


class Uni3D(nn.Module):
    def __init__(self, point_encoder):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.point_encoder = point_encoder

    def encode_pc(self, pc):
        xyz = pc[:, :, :3].contiguous()
        color = pc[:, :, 3:].contiguous()
        return self.point_encoder(xyz, color)

    def forward(self, pc, text, image):
        return {
            'text_embed': text,
            'pc_embed': self.encode_pc(pc),
            'image_embed': image,
            'logit_scale': self.logit_scale.exp(),
        }


def create_uni3d(args):
    """Create Uni3D model from args."""
    point_transformer = timm.create_model(
        args.pc_model,
        checkpoint_path=args.pretrained_pc,
        drop_path_rate=args.drop_path_rate,
    )
    point_encoder = PointcloudEncoder(point_transformer, args)
    return Uni3D(point_encoder=point_encoder)
