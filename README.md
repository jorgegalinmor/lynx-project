# Lynx X-ReID

Lynx re-identification project for wildlife monitoring and conservation.

## Description

This project implements re-identification methods for Iberian lynx using deep learning techniques. It leverages wildlife datasets and metric learning approaches for individual animal identification from camera trap images.

## Installation

```bash
# Install with uv
uv pip install -e .

# Or with pip
pip install -e .
```

## Dependencies

- PyTorch >= 2.1.0
- torchvision >= 0.16.0
- timm >= 0.9.0
- wildlife-datasets >= 0.1.0
- wildlife-tools
- pytorch-metric-learning >= 2.9.0
- And more (see pyproject.toml for full list)

## Usage

See the project scripts for training and evaluation:

- `reid_training.py` - Training script for re-identification models
- `run_experiment.py` - Run experiments
- `experiment_results.py` - Analyze experiment results
- `dataset_loader.py` - Dataset loading utilities

## License

See LICENSE file for details.
