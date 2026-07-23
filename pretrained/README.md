# Pretrained Weights

This directory stores pretrained model weights for DSBG-Net.

## Directory Structure

```
pretrained/
├── GLH-water/
│   └── iter_120000.pth    # Trained on GLH-water (120K iterations)
├── loveda/
│   └── iter_120000.pth    # Trained on LoveDA (120K iterations)
└── README.md
```

## Usage

### Training with pretrained DeepLabV3+ backbone

The ResNet-50 backbone will be automatically downloaded by MMSegmentation via `pretrained='open-mmlab://resnet50_v1c'`.

### Testing with trained weights

```bash
# Test on GLH-water
CUDA_VISIBLE_DEVICES=0 python -m tools.test \
    configs/dsbg_r50_glhwater_120k.py \
    pretrained/GLH-water/iter_120000.pth

# Test on LoveDA
CUDA_VISIBLE_DEVICES=0 python -m tools.test \
    configs/dsbg_r50_loveda_120k.py \
    pretrained/loveda/iter_120000.pth
```

## Download

| Dataset | Backbone | Iterations | Path |
|---------|----------|-----------|------|
| GLH-water | ResNet-50 | 120,000 | `pretrained/GLH-water/iter_120000.pth` |
| LoveDA | ResNet-50 | 120,000 | `pretrained/loveda/iter_120000.pth` |

## License

The pretrained weights are provided for research purposes only. Please refer to the [LICENSE](../LICENSE) file for details.
