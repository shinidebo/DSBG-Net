"""
Custom Transforms - 自定义数据变换
提供标签值映射变换，用于数据预处理。
"""
import numpy as np

from mmcv.transforms import BaseTransform
from mmseg.registry import TRANSFORMS


@TRANSFORMS.register_module()
class MapLabelValues(BaseTransform):
    def __init__(self, mapping):
        self.mapping = mapping

    def transform(self, results):
        gt = results.get('gt_seg_map', None)
        if gt is None:
            return results
        for src, dst in self.mapping.items():
            gt[gt == src] = dst
        results['gt_seg_map'] = gt
        return results
