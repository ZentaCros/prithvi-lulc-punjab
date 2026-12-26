<div align="center">

# Parameter-Efficient Adaptation of an Earth Observation Foundation Model for Land Cover Mapping

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-1b2230?style=flat-square&logo=python&logoColor=ff7a45)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-1b2230?style=flat-square&logo=pytorch&logoColor=ff7a45)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-1b2230?style=flat-square&labelColor=d9541e)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Manuscript-1b2230?style=flat-square&labelColor=d9541e)](#citation)
[![Sentinel-2](https://img.shields.io/badge/Data-Sentinel--2_L2A-1b2230?style=flat-square&labelColor=d9541e)](#data)

**A reproducible pipeline for adapting a 300M-parameter earth observation foundation model to land cover segmentation on consumer-grade hardware (6 GB VRAM).**

**[Paper (manuscript)](#citation)** · **[Live Dashboard](https://greenwatch-dashboard.vercel.app)** · **[Getting Started](#setup)**

[Key findings](#key-findings) · [Results](#results) · [Visual results](#visual-results) · [Models](#models) · [Project structure](#project-structure)

</div>

## Overview

This repository implements a parameter-efficient pipeline for adapting **NASA/IBM Prithvi-EO 2.0** (300M params) via **LoRA + selective block unfreezing** for 5-class land cover segmentation over **Lahore, Pakistan** using 11-band Sentinel-2 imagery, benchmarked against U-Net, DeepLabV3+, and MiT-B2+FPN. Zero-shot cross-city transfer is evaluated on **Gujranwala** without retraining.

<div align="center">
<img src="docs/Figure_1.png" alt="End-to-end methodology" width="95%"/>
<br/>
<sub><b>Figure 1:</b> End-to-end methodology, from data acquisition through model benchmarking to change detection and deployment.</sub>
</div>

## Key Findings

| | Finding | Detail |
|:---:|:---------|:--------|
| 1 | **Prithvi leads on OA, mIoU and mF1** | +1.86 pp mIoU over the best baseline (mean of 3 seeds) |
| 2 | **Best zero-shot transfer** | 58.74% mIoU on Gujranwala without retraining, +3.08 pp over the best baseline (seed 42) |
| 3 | **LoRA is efficient** | Only 37.6% of parameters are trainable (121.4M of 322.9M) |
| 4 | **Runs on consumer hardware** | All training on a single RTX 4050 (6 GB VRAM) with FP16 mixed precision |
| 5 | **Urbanization quantified** | +111.3 km² built-up expansion in Lahore between 2018 and 2026 |

## Architecture

<div align="center">
<img src="docs/Figure_2.png" alt="Prithvi-EO 2.0 + LoRA architecture" width="95%"/>
<br/>
<sub><b>Figure 2:</b> Prithvi-EO 2.0 adaptation: 16 frozen blocks with LoRA (r=64) + 8 fully unfrozen blocks + trainable decoder.</sub>
</div>

## Results

### Multi-Seed Patch-Level Evaluation (Lahore test set, seeds 42/123/7)

| Model | Encoder | Params | OA (%) | mIoU (%) | mF1 (%) |
|:------|:--------|-------:|-------:|---------:|--------:|
| U-Net | EfficientNet-B4 | 20M | 81.18 ± 0.11 | 59.16 ± 0.09 | 72.85 ± 0.07 |
| MiT-B2 + FPN | MiT-B2 | 26M | 80.61 ± 0.15 | 59.07 ± 0.09 | 72.73 ± 0.04 |
| DeepLabV3+ | ResNet-101 | 46M | 80.81 ± 0.07 | 59.05 ± 0.21 | 72.73 ± 0.17 |
| **Prithvi-EO 2.0** | **ViT + LoRA** | **322.9M** | **82.83 ± 0.35** | **61.02 ± 0.45** | **74.37 ± 0.35** |

<sub>Mean ± sample standard deviation over 3 seeds.</sub>

### Zero-Shot Cross-City Generalization (seed 42)

| Model | Lahore OA | Lahore mIoU | Gujranwala OA | Gujranwala mIoU |
|:------|----------:|------------:|--------------:|----------------:|
| U-Net | 82.46 | 59.39 | 90.74 | 55.66 |
| DeepLabV3+ | 82.71 | 60.07 | 90.80 | 54.93 |
| MiT-B2 + FPN | 82.46 | 59.50 | 90.77 | 55.10 |
| **Prithvi-EO 2.0** | **84.77** | **62.18** | **91.61** | **58.74** |

### LoRA Rank Ablation

| Rank | Trainable Params | Train % | mIoU (%) | OA (%) |
|-----:|-----------------:|--------:|---------:|-------:|
| 8 | 106.7M | 34.6% | 60.21 | 82.27 |
| 16 | 108.8M | 35.1% | 60.52 | 82.65 |
| 32 | 113.0M | 35.9% | 60.70 | 82.65 |
| **64** | **121.4M** | **37.6%** | **61.24** | **82.90** |

## Visual Results

### Prediction Comparison (Lahore test patches)

<div align="center">
<img src="docs/Figure_3.png" alt="Prediction comparison across models" width="95%"/>
<br/>
<sub>Qualitative comparison: RGB input, ground truth, and predictions from all four models.</sub>
</div>

### Change Detection (2018 to 2026)

<div align="center">
<img src="docs/Figure_4.png" alt="Change detection maps" width="95%"/>
<br/>
<sub>Prithvi-EO 2.0 land cover maps of Lahore for 2018 and 2026, compared via post-classification change detection.</sub>
</div>

## Models

| Model | Encoder | Total Params | Trainable | Strategy | Library |
|-------|---------|:-----------:|:---------:|----------|---------|
| U-Net | EfficientNet-B4 | 20M | 20M (100%) | Full fine-tune | SMP v0.6.0 |
| DeepLabV3+ | ResNet-101 | 46M | 46M (100%) | Full fine-tune | SMP v0.6.0 |
| MiT-B2 + FPN | MiT-B2 | 26M | 26M (100%) | Full fine-tune | SMP v0.6.0 |
| Prithvi-EO 2.0 | ViT (24 blocks) | 322.9M | 121.4M (37.6%) | LoRA (r=64) + 8 unfrozen blocks | Terratorch + PEFT |

> [!NOTE]
> **Training config:** 50 epochs, AdamW optimizer, OneCycleLR scheduler, Dice + Focal loss (0.5 each). Batch size 8 for the baselines; batch size 2 with FP16 mixed precision for Prithvi-EO 2.0.

## Setup

### Requirements

- Python 3.10+
- NVIDIA GPU with 6+ GB VRAM (tested on RTX 4050 Laptop)
- CUDA 11.8+

### Installation

```bash
git clone https://github.com/ZentaCros/prithvi-lulc-punjab.git
cd prithvi-lulc-punjab
pip install -r requirements.txt
```

### Data

All satellite imagery is sourced from [Google Earth Engine](https://earthengine.google.com/):

| Dataset | Source | Resolution | Use |
|---------|--------|-----------|-----|
| Sentinel-2 L2A | Copernicus/ESA | 10 m | 10 spectral bands + NDVI |
| ESA WorldCover 2021 | ESA | 10 m | Ground truth (remapped to 5 classes) |
| Hansen Forest Change | UMD/Google | 30 m | Validation |

**LULC Classes:** Vegetation · Built-up · Cropland · Water · Barren

Run the scripts in `data_download/` to export composites, then download from Google Drive.

### Training

```bash
# Multi-seed baselines (U-Net, DeepLabV3+, MiT-B2+FPN)
python training/run_multiseed.py

# Prithvi-EO 2.0 + LoRA
python training/train_prithvi.py

# LoRA rank ablation
python training/run_lora_ablation.py
```

### Evaluation

```bash
# Full-city inference + zero-shot Gujranwala transfer
python evaluation/inference.py

# Compute metrics
python evaluation/evaluate_true_metrics.py

# Statistical significance
python evaluation/significance_tests.py
```

## Project Structure

<details>
<summary>Show the folder tree</summary>

```
prithvi-lulc-punjab/
├── data_download/           # Google Earth Engine export scripts
│   ├── gee_sentinel2_export.js
│   ├── gee_sentinel2_2021_export.js
│   ├── gee_lahore_2026_export.js
│   ├── gee_gujranwala_export.js
│   ├── gee_gujranwala_dryseason_export.js
│   ├── gee_worldcover_export.js
│   └── gee_hansen_export.js
├── preprocessing/
│   └── prepare_patches.py   # Patch extraction (256x256, 70/15/15 stratified split)
├── training/
│   ├── train.py             # Baseline training (U-Net, DeepLabV3+, MiT-B2+FPN)
│   ├── train_prithvi.py     # Prithvi-EO 2.0 + LoRA fine-tuning
│   ├── dataset.py           # 11-band Sentinel-2 dataset loader
│   ├── losses.py            # Dice + Focal loss (0.5 each)
│   ├── run_multiseed.py     # Multi-seed experiment runner (seeds 42, 123, 7)
│   └── run_lora_ablation.py # LoRA rank sweep (r = 8, 16, 32, 64)
├── evaluation/
│   ├── inference.py         # Full-city inference + zero-shot transfer
│   ├── evaluate_true_metrics.py  # OA, mIoU, mF1, per-class metrics
│   ├── significance_tests.py     # Statistical significance analysis
│   └── generate_panel_4models.py # Figure generation
├── webapp/                  # Interactive Leaflet.js dashboard
├── docs/                    # README figures
├── requirements.txt
├── LICENSE
└── README.md
```

</details>

## Web Dashboard

[![Live Dashboard](https://img.shields.io/badge/Live_Demo-greenwatch--dashboard.vercel.app-d9541e?style=for-the-badge&logo=vercel&logoColor=white)](https://greenwatch-dashboard.vercel.app)

An interactive Leaflet.js dashboard for exploring LULC maps and change detection results across both cities and all time periods.

**[greenwatch-dashboard.vercel.app](https://greenwatch-dashboard.vercel.app)** · [Source code](https://github.com/ZentaCros/greenwatch-dashboard)

```bash
# Or run locally
cd webapp
python -m http.server 8000
# Open http://localhost:8000
```

## Citation

If you use this code or data, please cite:

```bibtex
@unpublished{azeem2026parameter,
  title={Parameter-Efficient Adaptation of an Earth Observation Foundation Model
         for Land Cover Mapping: Hybrid {LoRA} Fine-Tuning Evaluated on
         {Sentinel-2} Imagery in {Punjab}, {Pakistan}},
  author={Azeem, Muhammad Hamza},
  year={2026},
  note={Manuscript}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

<br>

<div align="center">
<sub>Built with limited resources, unlimited curiosity.</sub><br>
<sub>Author: Muhammad Hamza Azeem (<a href="https://github.com/ZentaCros">@ZentaCros</a>)</sub>
</div>
