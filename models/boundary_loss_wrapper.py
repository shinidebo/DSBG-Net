"""
BoundaryLossWrapper - Boundary Loss Wrapper (边界损失封装)
在边界区域对交叉熵损失进行加权，增强模型对边界的分割能力。
"""
import torch
import torch.nn.functional as F
from torch import nn
from mmseg.registry import MODELS


@MODELS.register_module()
class BoundaryLossWrapper(nn.Module):
    def __init__(self, loss_weight=1.0, ignore_index=255):
        super().__init__()
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.loss_name = 'loss_boundary'

    def forward(
        self,
        seg_logits,
        seg_label,
        weight=None,
        ignore_index=None,
        reduction='mean',
        avg_factor=None,
        **kwargs,
    ):
        if ignore_index is None:
            ignore_index = self.ignore_index
        if seg_label.dim() == 4:
            seg_label = seg_label.squeeze(1)
        seg_label = seg_label.long()
        n, c, h, w = seg_logits.shape
        device = seg_logits.device
        valid_mask = seg_label != ignore_index
        if not valid_mask.any():
            return seg_logits.new_tensor(0.0)
        ce = F.cross_entropy(
            seg_logits,
            seg_label,
            reduction='none',
            ignore_index=ignore_index,
        )
        with torch.no_grad():
            gt = seg_label.clone().float()
            gt[~valid_mask] = 0
            gt = gt.unsqueeze(1)
            max_map = F.max_pool2d(gt, kernel_size=3, stride=1, padding=1)
            min_map = -F.max_pool2d(-gt, kernel_size=3, stride=1, padding=1)
            boundary = (max_map - min_map) > 0
            boundary = boundary.squeeze(1)
            boundary = boundary & valid_mask
            boundary = boundary.float()
        loss_map = ce * boundary
        if weight is not None:
            if weight.dim() == 4:
                weight = weight.squeeze(1)
            loss_map = loss_map * weight
        if reduction == 'sum':
            loss = loss_map.sum()
        else:
            denom = boundary.sum().clamp_min(1.0)
            loss = loss_map.sum() / denom
        return loss * self.loss_weight
