# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PyTorch-based deep learning research project for image classification using custom CNN architectures. Focuses on models with Gaussian blur preprocessing and depthwise-separable convolutions, evaluated on CIFAR-10/100, Stanford Dogs, and ImageNet Rescaled Subsets.

## Running Scripts

There is no build system. Run scripts directly:

```bash
# Train on CIFAR-10
python testNet_CIFAR10.py

# Train on ImageNet-based datasets
python BTImages.py

# Inspect model architecture and parameters
python checkmodel.py

# Count FLOPs/MACs
python ptflops_count.py
```

## Dependencies

```
torch, torchvision, torchsummary, ptflops, scipy, numpy
```

## Data Paths

Scripts expect datasets at relative paths from the workspace root:
- CIFAR-10/100: `../../dataML/` (overridable via `-r` flag in `testNet_CIFAR10.py`)
- ImageNet Rescaled Subsets: `../../datasets/ImageNet_Rescaled_Subsets/ReIN<N>/`

Checkpoints and logs are written to `./checkpoints/<arch>_<action>/`.

## Architecture Overview

### Model Definitions (`models/`)

- **`models/modelBT1.py`** — Primary model file containing all CNN architectures:
  - `TestNet`: Simple 3-layer CNN for CIFAR-10 (32×32 input, 10 classes)
  - `NetBT1`: Advanced CNN with 9-channel input (3 RGB + 6 Gaussian-blurred variants at different sigmas), uses depthwise-separable convolutions (`moduleDP`)
  - `NetBT2`: Similar to NetBT1 with parameterized number of classes; used for ImageNet and fine-grained datasets
  - `moduleDP`: Reusable depthwise-separable convolution block

- **`models/colabmodel.py`** — Contains `TestNet` (simpler variant, used by `testNet_CIFAR10.py`)

- **`models/cross_entropy.py`** — Loss functions: `LabelSmoothingCrossEntropy`, `LearnableLabelSmoothingCrossEntropy`, `SoftTargetCrossEntropy`

- **`models/datasets.py`** — `StanfordDogs` PyTorch dataset class (loads `.mat` annotation files via scipy)

### Training Pipelines

**`testNet_CIFAR10.py`**: CIFAR-10 pipeline using `TestNet`. SGD optimizer, multi-step LR schedule, label smoothing loss. Supports CIFAR-100 and Stanford Dogs via dataset flag.

**`BTImages.py`**: ImageNet pipeline using `NetBT2`. Resizes to 224×224, tracks top-1 and top-5 accuracy, saves training plots.

### Utilities

- **`writeLogAcc.py`**: Timestamped accuracy logging helper
- **`checkmodel.py`**: Prints model summary via `torchsummary`
- **`ptflops_count.py`**: Computes FLOPs/MACs using `ptflops`

## Key Design Patterns

The Gaussian blur preprocessing is a core design choice: instead of passing raw RGB images, `NetBT1`/`NetBT2` concatenate the original image with blurred versions (multiple sigma values) to create a 9-channel input tensor. This blurring is applied inside the model's `forward()` method using `torchvision.transforms.functional.gaussian_blur`.
