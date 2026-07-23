"""
BranchAttention - Branch Attention Module (分支注意力模块)
对多个分支特征进行全局池化后通过FC层生成注意力权重，实现自适应分支加权。
"""
import torch
from torch import nn


class BranchAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc1 = nn.Linear(channels, hidden)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden, 1)

    def forward(self, features):
        if not isinstance(features, (list, tuple)):
            raise TypeError('features must be a list or tuple of tensors')
        if len(features) == 0:
            return list(features)
        pooled = torch.stack([feat.mean(dim=(2, 3)) for feat in features], dim=1)
        b, n, c = pooled.shape
        scores = self.fc2(self.act(self.fc1(pooled.reshape(b * n, c)))).reshape(b, n)
        weights = torch.softmax(scores, dim=1).reshape(b, n, 1, 1, 1)
        outputs = [feat * weights[:, i] for i, feat in enumerate(features)]
        return outputs
