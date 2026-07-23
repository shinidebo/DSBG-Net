"""
DSASPPHead - Basic DS-ASPP Head (基础方向蛇形ASPP头)
将DSConv集成到ASPP结构中，作为DSASPPHeadBA_GGPA的简化参考版本。
"""
import torch
import torch.nn.functional as F
from torch import nn
from mmcv.cnn import ConvModule
from mmseg.registry import MODELS
from mmseg.models.decode_heads.aspp_head import ASPPHead
from mmseg.models.utils import resize
from .dsconv import DSConv


@MODELS.register_module()
class DSASPPHead(ASPPHead):
    def __init__(
        self,
        ds_kernel_size=3,
        ds_extend_scope=1.0,
        ds_if_offset=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dsconv_x = DSConv(
            self.in_channels,
            self.channels,
            ds_kernel_size,
            ds_extend_scope,
            0,
            ds_if_offset,
        )
        self.dsconv_y = DSConv(
            self.in_channels,
            self.channels,
            ds_kernel_size,
            ds_extend_scope,
            1,
            ds_if_offset,
        )
        self.bottleneck = ConvModule(
            (len(self.dilations) + 3) * self.channels,
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )

    def _forward_feature(self, inputs):
        x = self._transform_inputs(inputs)
        aspp_outs = [
            resize(
                self.image_pool(x),
                size=x.size()[2:],
                mode='bilinear',
                align_corners=self.align_corners,
            )
        ]
        aspp_outs.extend(self.aspp_modules(x))
        ds_x = self.dsconv_x(x)
        ds_y = self.dsconv_y(x)
        ds_x = F.interpolate(
            ds_x, size=x.size()[2:], mode='bilinear', align_corners=self.align_corners
        )
        ds_y = F.interpolate(
            ds_y, size=x.size()[2:], mode='bilinear', align_corners=self.align_corners
        )
        aspp_outs.append(ds_x)
        aspp_outs.append(ds_y)
        aspp_outs = torch.cat(aspp_outs, dim=1)
        feats = self.bottleneck(aspp_outs)
        return feats
