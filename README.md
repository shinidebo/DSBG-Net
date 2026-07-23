# DSBG-Net

**Resolving Shadows and Slender Structures: Reliable Water Segmentation in Complex Remote Sensing Scenarios**

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-ee4c2c.svg)](https://pytorch.org/)
[![MMSegmentation](https://img.shields.io/badge/MMSegmentation-1.2-orange.svg)](https://github.com/open-mmlab/mmsegmentation)

This repository contains the official implementation of the paper:

> **Resolving Shadows and Slender Structures: Reliable Water Segmentation in Complex Remote Sensing Scenarios**
>
> Chao Sun, Kangbo Xu, et al.

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Testing](#testing)
- [Experimental Results](#experimental-results)
- [Citation](#citation)
- [License](#license)

## Overview

Water body segmentation from remote sensing imagery is a critical task in environmental monitoring, flood assessment, and water resource management. However, existing methods struggle with two major challenges: **shadow interference** and **slender water body detection** (e.g., narrow rivers and streams). Shadows cast by buildings, terrain, and vegetation often exhibit spectral characteristics similar to water, leading to frequent false positives. Meanwhile, slender water structures are easily lost during the multi-scale feature extraction process due to their limited spatial extent.

DSBG-Net addresses these challenges through three innovative modules built on top of the DeepLabV3+ encoder-decoder framework, specifically designed for reliable water segmentation in complex remote sensing scenarios.

## Model Architecture

DSBG-Net builds upon the DeepLabV3+ framework with a ResNet-50 backbone and introduces three key modules in the decode head:

### 1. Direction-aware Snake Convolution (DSConv)

Standard convolution kernels have fixed receptive fields that struggle to capture the elongated, curvilinear structures of rivers and streams. DSConv introduces **deformable serpentine sampling** along two orthogonal directions (horizontal and vertical):

- A learnable offset predictor generates per-pixel spatial offsets conditioned on the input features.
- The offsets are decomposed into x-axis (horizontal branch) and y-axis (vertical branch) components.
- Each branch performs bilinear grid sampling along its designated direction with boundary padding, allowing the convolution to follow the geometry of elongated water bodies rather than being constrained to a regular grid.
- The two directional branches are concatenated and projected back to the target channel dimension.

### 2. Branch Attention Module (BAM)

Multi-scale feature extraction in ASPP treats all dilation branches equally, which may not be optimal for every input scene. BAM introduces **adaptive branch-level weighting**:

- Each DSASPP branch (including the two DSConv branches) is compressed into a global descriptor via global average pooling.
- All branch descriptors are stacked and fed into a shared two-layer MLP (channels → reduced channels → 1).
- Softmax normalization produces branch-wise attention weights that sum to 1.
- The weights are broadcast and applied to recalibrate each branch before fusion, allowing the model to adaptively emphasize the most informative scales for each input scene.

### 3. Globally Guided Pyramid Attention (GGPA)

Effective water segmentation requires both local texture discrimination and scene-level structural understanding. GGPA combines **local multi-scale processing** with **global guidance**:

- **Local Pyramid**: A fused feature map is projected and processed through multiple dilated convolutions at different rates. Each branch is further refined by Direction-Aware Attention (DAA), which decomposes spatial attention along height and width dimensions via average pooling, channel compression, and sigmoid activation.
- **Linear Global Guidance Vector**: In parallel with the local pyramid, a lightweight linear attention mechanism aggregates the entire feature map into a compact global guidance vector. This uses positive feature mapping (ELU+1) for efficient kernel estimation with linear complexity.
- **Global Guidance Fusion**: The global guidance vector predicts per-scale fusion weights via an MLP. These weights produce a weighted sum of the local pyramid features, and the broadcast global feature map is added.
- **Residual Gating**: The final output applies residual enhancement with a learnable scalar gate initialized to zero, ensuring the module approaches identity mapping at the start of training for stable optimization.

### Loss Functions

The training uses a combination of three losses:

- **Cross-Entropy Loss** with class-weighted supervision (water class weighted 2× to handle class imbalance)
- **Dice Loss** for region-level overlap optimization
- **Boundary Loss** (custom `BoundaryLossWrapper`) that applies cross-entropy loss only at boundary regions where label transitions occur, enhancing boundary delineation

## Repository Structure

```
DSBG-Net/
├── configs/
│   ├── dsbg_r50_glhwater_120k.py        # GLH-water training config
│   └── dsbg_r50_loveda_120k.py          # LoveDA training config
├── models/
│   ├── __init__.py                      # Module registration
│   ├── dsconv.py                        # DSConv: Direction-aware Snake Convolution
│   ├── branch_attention.py              # BAM: Branch Attention Module
│   ├── ggpa.py                          # GGPA: Global Guided Pyramid Attention
│   ├── ds_aspp_head.py                  # Simplified DS-ASPP head (reference)
│   ├── dsaspp_head_ba_ggpa.py           # Main decode head (DSASPPHeadBA_GGPA)
│   └── boundary_loss_wrapper.py         # Boundary-aware loss
├── tools/                               # MMSegmentation training/testing tools
│   ├── train.py                         # Training entry point
│   ├── test.py                          # Testing entry point
│   ├── dist_train.sh                    # Multi-GPU training script
│   ├── dist_test.sh                     # Multi-GPU testing script
│   ├── analysis_tools/                  # Log analysis, benchmarking, etc.
│   └── ...
├── pretrained/
│   ├── README.md                        # Pretrained weight download instructions
│   ├── GLH-water/iter_120000.pth        # Pretrained weights (GLH-water)
│   └── loveda/iter_120000.pth           # Pretrained weights (LoveDA)
├── custom_transforms.py                 # MapLabelValues transform
├── requirements.txt
├── environment.yml
├── CONTRIBUTING.md
├── LICENSE
└── README.md
```

## Installation

### Prerequisites

- Linux or Windows
- Python >= 3.10
- CUDA >= 11.8
- PyTorch >= 2.1.0

### Step 1: Create Environment

```bash
conda create -n dsbg python=3.10 -y
conda activate dsbg
```

### Step 2: Install PyTorch

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Step 3: Install MMSegmentation Ecosystem

```bash
pip install -U openmim
mim install mmcv>=2.0.0
pip install mmengine>=0.10.0
pip install mmsegmentation>=1.2.0
```

### Step 4: Install Other Dependencies

```bash
pip install -r requirements.txt
```

Alternatively, use conda to set up the full environment:

```bash
conda env create -f environment.yml
conda activate dsbg
```

## Dataset Preparation

### GLH-water Dataset

The GLH-water dataset is a large-scale binary water body segmentation benchmark covering diverse geographical regions.

1. Download the GLH-water dataset from the official source.
2. Organize the dataset as follows:

```
data/
└── GLH-water/
    ├── new_train/
    │   ├── img/
    │   │   ├── image_001.png
    │   │   └── ...
    │   └── label/
    │       ├── image_001.png
    │       └── ...
    ├── new_val/
    │   ├── img/
    │   └── label/
    └── new_test/
        ├── img/
        └── label/
```

3. Update `data_root` in `configs/dsbg_r50_glhwater_120k.py` to point to your GLH-water directory.

### LoveDA Dataset

The LoveDA dataset is a multi-class land cover dataset. In this project, it is used for **binary water segmentation** (water vs. background), with non-water classes mapped to background during preprocessing.

1. Download the LoveDA dataset from the official source.
2. Organize the dataset as follows:

```
data/
└── processed/
    └── final/
        ├── new_train/
        │   ├── img/
        │   └── label/
        ├── new_val/
        │   ├── img/
        │   └── label/
        └── new_test/
            ├── img/
            └── label/
```

3. Update `data_root` in `configs/dsbg_r50_loveda_120k.py` to point to your processed LoveDA directory.

## Training

### Train on GLH-water

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/dsbg_r50_glhwater_120k.py

# Multi-GPU (e.g., 4 GPUs)
bash tools/dist_train.sh configs/dsbg_r50_glhwater_120k.py 4
```

### Train on LoveDA

```bash
# Single GPU
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/dsbg_r50_loveda_120k.py

# Multi-GPU (e.g., 4 GPUs)
bash tools/dist_train.sh configs/dsbg_r50_loveda_120k.py 4
```

### Training Tips

- The default training schedule is 120K iterations with a batch size of 4 per GPU.
- Training logs and checkpoints are saved to the `work_dir` specified in the config file.
- You can override the work directory: `python tools/train.py configs/xxx.py --work-dir your/path`
- The config files contain `custom_imports` that automatically register DSBG-Net's custom modules.

## Testing

### Evaluate on GLH-water

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    configs/dsbg_r50_glhwater_120k.py \
    pretrained/GLH-water/iter_120000.pth
```

### Evaluate on LoveDA

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    configs/dsbg_r50_loveda_120k.py \
    pretrained/loveda/iter_120000.pth
```

### Visualize Predictions

```bash
CUDA_VISIBLE_DEVICES=0 python tools/test.py \
    configs/dsbg_r50_glhwater_120k.py \
    pretrained/GLH-water/iter_120000.pth \
    --show-dir work_dirs/vis_results
```

## Experimental Results

### GLH-water Dataset

| Method | IoU (%) | F-score (%) | Precision (%) | Recall (%) |
|--------|---------|-------------|---------------|------------|
| DeepLabV3+ | 85.15 | 92.01 | 90.16 | 93.83 |
| HRNet-W48 | 86.95 | 92.64 | 94.42 | 90.76 |
| MANet | 87.37 | 92.82 | 93.74 | 91.88 |
| SegFormer | 88.07 | 93.19 | 93.61 | 92.71 |
| **DSBG-Net (Ours)** | **91.00** | **95.29** | **94.47** | **96.11** |

### LoveDA Dataset (Water Class)

| Method | IoU (%) | F-score (%) | Precision (%) | Recall (%) |
|--------|---------|-------------|---------------|------------|
| DeepLabV3+ | 71.96 | 83.39 | 83.60 | 83.10 |
| HRNet-W48 | 74.25 | 84.49 | 88.10 | 81.21 |
| MANet | 72.79 | 84.05 | 83.70 | 84.58 |
| SegFormer | 73.32 | 84.46 | 85.29 | 83.87 |
| **DSBG-Net (Ours)** | **78.13** | **87.72** | **89.84** | **85.70** |

## Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{sun2026dsbg,
  title={Resolving Shadows and Slender Structures: Reliable Water Segmentation in Complex Remote Sensing Scenarios},
  author={Sun, Chao and Xu, Kangbo and others},
  journal={},
  year={2026}
}
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgements

This project is built upon the following open-source projects:

- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) — OpenMMLab Semantic Segmentation Toolbox and Benchmark.
- [mmcv](https://github.com/open-mmlab/mmcv) — OpenMMLab Computer Vision Foundation.
- [DeepLabV3+](https://arxiv.org/abs/1802.02611) — Encoder-Decoder with Atrous Separable Convolution.

We thank the authors of these projects for making their code publicly available.
