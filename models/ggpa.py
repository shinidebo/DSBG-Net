"""
GGPA - Global Guided Pyramid Attention + Residual Enhancement (全局引导金字塔注意力+残差增强)
包含方向感知注意力、线性全局注意力、金字塔注意力以及残差增强模块。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionAwareAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv_reduce_h = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.conv_reduce_w = nn.Conv2d(channels, mid, kernel_size=1, bias=True)
        self.conv_expand_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_expand_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x):
        b, c, h, w = x.size()
        h_pool = x.mean(dim=3, keepdim=True)
        w_pool = x.mean(dim=2, keepdim=True)
        h_att = self.conv_expand_h(F.relu(self.conv_reduce_h(h_pool)))
        w_att = self.conv_expand_w(F.relu(self.conv_reduce_w(w_pool)))
        h_att = torch.sigmoid(h_att)
        w_att = torch.sigmoid(w_att)
        return x * h_att * w_att


class LinearGlobalAttention(nn.Module):
    def __init__(self, in_channels, embed_dim=256, num_queries=16, out_channels=None):
        super().__init__()
        self.num_queries = num_queries
        self.q_embed = nn.Parameter(torch.randn(num_queries, embed_dim))
        self.proj_k = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)
        self.proj_v = nn.Conv2d(in_channels, embed_dim, kernel_size=1, bias=False)
        self.q_to_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.proj_out = nn.Linear(embed_dim, self.out_channels)

    def _phi(self, x):
        return F.elu(x, inplace=False) + 1.0

    def forward(self, x):
        b, c, h, w = x.size()
        k = self.proj_k(x).flatten(2).transpose(1, 2)
        v = self.proj_v(x).flatten(2).transpose(1, 2)
        q = self.q_embed.unsqueeze(0).expand(b, -1, -1)
        qk = self.q_to_k(q)
        k_phi = self._phi(k)
        v_phi = v
        kv = torch.einsum('bnd,bne->bde', k_phi, v_phi)
        q_phi = self._phi(qk)
        g = torch.einsum('bqd,bde->bqe', q_phi, kv)
        k_sum = k_phi.sum(dim=1)
        denom = torch.einsum('bqd,bd->bq', q_phi, k_sum).unsqueeze(-1) + 1e-6
        g = g / denom
        g = g.mean(dim=1)
        g = self.proj_out(g)
        return g


class GlobalGuidedPyramidAttention(nn.Module):
    def __init__(self, in_channels, out_channels, num_queries=16, dilations=(1, 6), reduction=16):
        super().__init__()
        self.out_channels = out_channels
        self.dilations = list(dilations)
        self.proj = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn_proj = nn.BatchNorm2d(out_channels)
        self.local_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=d, dilation=d, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                DirectionAwareAttention(out_channels, reduction=reduction)
            )
            for d in self.dilations
        ])
        self.global_attn = LinearGlobalAttention(in_channels, embed_dim=max(64, out_channels // 2), num_queries=num_queries, out_channels=out_channels)
        self.alpha_mlp = nn.Sequential(
            nn.Linear(out_channels, max(8, out_channels // reduction)),
            nn.ReLU(inplace=True),
            nn.Linear(max(8, out_channels // reduction), len(self.dilations))
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        b, c, h, w = x.size()
        xp = F.relu(self.bn_proj(self.proj(x)), inplace=True)
        local_feats = [m(xp) for m in self.local_convs]
        g = self.global_attn(x)
        alpha_logits = self.alpha_mlp(g)
        alpha = torch.softmax(alpha_logits, dim=-1)
        weighted = 0
        for i, f in enumerate(local_feats):
            ai = alpha[:, i].view(b, 1, 1, 1)
            weighted = weighted + f * ai
        g_map = g.view(b, self.out_channels, 1, 1).expand(b, self.out_channels, h, w)
        out = self.fuse(weighted + g_map)
        return out


class JZTResidualEnhance(nn.Module):
    def __init__(self, in_channels, out_channels, dilations=(1, 3)):
        super().__init__()
        allowed = (1, 3, 5)
        d = [x for x in dilations if x in allowed]
        self.dilations = tuple(d) if len(d) > 0 else (1, 3)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.module = GlobalGuidedPyramidAttention(
            in_channels=in_channels,
            out_channels=out_channels,
            dilations=self.dilations
        )

    def forward(self, fused):
        return fused + self.gamma * self.module(fused)
