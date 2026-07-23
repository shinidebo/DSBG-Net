"""
DSASPPHeadBA_GGPA - DSASPP Head with Branch Attention and GGPA (主解码头)
结合方向蛇形卷积(DSConv)、分支注意力(BAM)和全局引导金字塔注意力(GGPA)的解码头。
这是DSBG-Net模型的核心解码头模块。
"""
import torch
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmseg.models.decode_heads.sep_aspp_head import DepthwiseSeparableASPPHead
from mmseg.models.utils import resize
from mmseg.registry import MODELS

from .dsconv import DSConv
from .branch_attention import BranchAttention
from .ggpa import JZTResidualEnhance


@MODELS.register_module()
class JZTDepthwiseSeparableASPPHead(DepthwiseSeparableASPPHead):
    def __init__(self, jzt_cfg=None, **kwargs):
        super().__init__(**kwargs)
        jzt_cfg = {} if jzt_cfg is None else jzt_cfg
        self.jzt_enhance = JZTResidualEnhance(
            in_channels=self.channels,
            out_channels=self.channels,
            **jzt_cfg,
        )

    def forward(self, inputs):
        x = self._transform_inputs(inputs)
        aspp_outs = [
            resize(
                self.image_pool(x),
                size=x.size()[2:],
                mode='bilinear',
                align_corners=self.align_corners)
        ]
        aspp_outs.extend(self.aspp_modules(x))
        aspp_outs = torch.cat(aspp_outs, dim=1)
        output = self.bottleneck(aspp_outs)
        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners)
            output = torch.cat([output, c1_output], dim=1)
        output = self.sep_bottleneck[0](output)
        with torch.autocast(device_type=output.device.type, enabled=False):
            output = output.float()
            output = self.jzt_enhance(output)
        output = self.sep_bottleneck[1](output)
        output = self.cls_seg(output)
        return output


@MODELS.register_module()
class DSASPPHeadBA_GGPA(DepthwiseSeparableASPPHead):
    def __init__(
        self,
        ds_kernel_size=3,
        ds_extend_scope=1.0,
        ds_if_offset=True,
        branch_reduction=16,
        jzt_cfg=None,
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
        self.branch_attention = BranchAttention(self.channels, reduction=branch_reduction)
        branch_count = len(self.dilations) + 3
        total_channels = branch_count * self.channels
        self.bottleneck = ConvModule(
            total_channels,
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
        )
        jzt_cfg = {} if jzt_cfg is None else jzt_cfg
        self.jzt_enhance = JZTResidualEnhance(
            in_channels=self.channels,
            out_channels=self.channels,
            **jzt_cfg,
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
        branches = aspp_outs + [ds_x, ds_y]
        branches = self.branch_attention(branches)
        feats = torch.cat(branches, dim=1)
        feats = self.bottleneck(feats)
        return feats

    def forward(self, inputs):
        output = self._forward_feature(inputs)
        if self.c1_bottleneck is not None:
            c1_output = self.c1_bottleneck(inputs[0])
            output = resize(
                input=output,
                size=c1_output.shape[2:],
                mode='bilinear',
                align_corners=self.align_corners,
            )
            output = torch.cat([output, c1_output], dim=1)
        output = self.sep_bottleneck[0](output)
        with torch.autocast(device_type=output.device.type, enabled=False):
            output = output.float()
            output = self.jzt_enhance(output)
        output = self.sep_bottleneck[1](output)
        output = self.cls_seg(output)
        return output
