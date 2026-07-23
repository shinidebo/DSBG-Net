"""
DSConv - Direction-aware Snake Convolution Module (方向蛇形采样卷积)
通过可变形采样实现沿水平/垂直方向的蛇形卷积操作。
"""
import torch
import torch.nn.functional as F
from torch import nn


class DSConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, extend_scope, morph, if_offset):
        super().__init__()
        self.offset_conv = nn.Conv2d(in_ch, 2 * kernel_size, 3, padding=1)
        self.bn = nn.BatchNorm2d(2 * kernel_size)
        self.kernel_size = kernel_size
        self.extend_scope = extend_scope
        self.morph = morph
        self.if_offset = if_offset
        self.proj = nn.Conv2d(in_ch * kernel_size, out_ch, 1)
        self.gn = nn.GroupNorm(out_ch // 4, out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        n, c, h, w = x.shape
        offset = self.offset_conv(x)
        offset = self.bn(offset)
        offset = torch.tanh(offset)
        y_offset, x_offset = torch.split(offset, self.kernel_size, dim=1)
        base_y = torch.linspace(-1.0, 1.0, h, device=x.device)
        base_x = torch.linspace(-1.0, 1.0, w, device=x.device)
        base_y, base_x = torch.meshgrid(base_y, base_x, indexing='ij')
        base_y = base_y.unsqueeze(0).expand(n, h, w)
        base_x = base_x.unsqueeze(0).expand(n, h, w)
        samples = []
        for i in range(self.kernel_size):
            if self.morph == 0:
                dx = x_offset[:, i]
                if self.if_offset:
                    grid_x = base_x + dx * self.extend_scope * (2.0 / max(w, 1))
                else:
                    grid_x = base_x
                grid_y = base_y
            else:
                dy = y_offset[:, i]
                if self.if_offset:
                    grid_y = base_y + dy * self.extend_scope * (2.0 / max(h, 1))
                else:
                    grid_y = base_y
                grid_x = base_x
            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid = grid.to(x.dtype)
            out = F.grid_sample(x, grid, align_corners=True, mode='bilinear', padding_mode='border')
            samples.append(out)
        feat = torch.cat(samples, dim=1)
        feat = self.proj(feat)
        feat = self.gn(feat)
        feat = self.relu(feat)
        return feat
