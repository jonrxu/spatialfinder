# SpatialFinder

**Human-in-the-Loop Region Selection for Spatial Transcriptomics**

[![Paper](https://img.shields.io/badge/Paper-bioRxiv-b31b1b)](https://www.biorxiv.org/content/10.1101/2025.08.16.670684)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)

SpatialFinder is a framework that combines vision-language models (VLMs) with pathologist-guided active learning to identify informative subregions in histology images for spatial transcriptomics. By integrating high-level semantic features from a VLM with fine-grained cellular labels derived through active learning, SpatialFinder enables targeted selection of small regions likely to capture transcriptomic heterogeneity.

---

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Data](#data)
- [Pipeline Overview](#pipeline-overview)
- [Usage](#usage)
- [Reproducing Paper Results](#reproducing-paper-results)
- [Method-to-Code Mapping](#method-to-code-mapping)
- [TissueLab Integration](#tissuelab-integration)
- [Citation](#citation)

---

## Overview

Spatial transcriptomics technologies allow researchers to measure gene expression while preserving spatial context. However, sequencing entire tissue sections is often cost-prohibitive, making intelligent region-of-interest (ROI) selection critical. SpatialFinder addresses this by:

1. **Patch-level morphological encoding** using MUSK (1024-dim embeddings) for visual diversity scoring
2. **Nucleus-level classification** using PLIP embeddings with pathologist-guided active learning
3. **Hybrid scoring** combining visual and cellular diversity for ROI ranking
4. **Text-guided search** for hypothesis-driven region selection (e.g., "tumor," "immune infiltration")

![SpatialFinder Framework](images/framework.jpeg)

---

## Installation

### Prerequisites

- Python 3.9+
- CUDA 11.3+ (for GPU acceleration)
- Conda (recommended)

### Environment Setup

We provide a comprehensive conda environment file. Create and activate the environment:

```bash
# Clone the repository
git clone https://github.com/jonrxu/spatialfinder.git
cd spatialfinder

# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate spatialfinder
```

### Environment Files

| File | Description |
|------|-------------|
| `environment.yml` | **Primary environment** - use this for all analyses |
| `requirements.txt` | Pip-only alternative (may require manual PyTorch/CUDA setup) |

### Model Weights

SpatialFinder uses pre-trained models that will be downloaded automatically on first use:

- **PLIP** (`vinid/plip`): Downloaded via HuggingFace Transformers
- **MUSK** (`musk_large_patch16_384`): Downloaded via timm

---

## Data

### Public Datasets

All datasets used in this study are publicly available from 10x Genomics:

| Tissue | Link |
|--------|------|
| Prostate Cancer (FFPE) | [Download](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-human-prostate-cancer-ffpe) |
| Lung Cancer (FFPE) | [Download](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-human-lung-cancer-post-xenium-expt) |
| Colon Cancer (FFPE) | [Download](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-of-human-crc) |
| Kidney (FFPE) | [Download](https://www.10xgenomics.com/datasets/visium-hd-cytassist-gene-expression-libraries-human-kidney-ffpe) |

### Data Structure

After downloading, organize data as follows:

```
data/
├── cell_data/
│   ├── prostate/
│   │   ├── tissue_image_cropped.tiff
│   │   ├── tissue_positions.parquet
│   │   ├── filtered_feature_bc_matrix.h5
│   │   └── scalefactors_json.json
│   ├── lung/
│   ├── colon/
│   └── kidney/
└── preprocessing/
    ├── annotations/
    │   ├── raw/              # Pathologist annotations (HDF5)
    │   └── classifiers/      # Trained XGBoost models
    ├── StarDist/             # Nucleus segmentation results
    └── MUSK/                 # Patch embeddings
```

---

## Pipeline Overview

SpatialFinder consists of four main stages:

```
┌─────────────────────────────────────────────────────────────────────┐
│  1. PREPROCESSING                                                   │
│     • Crop tissue region from WSI                                   │
│     • Tile into 224×224 patches                                     │
│     • Nucleus segmentation with StarDist                            │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│  2. FEATURE EXTRACTION                                              │
│     • MUSK embeddings for patches (1024-dim)                        │
│     • PLIP embeddings for nuclei (512-dim)                          │
│     • Background filtering                                          │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│  3. ACTIVE LEARNING (Human-in-the-Loop)                             │
│     • Zero-shot initialization with PLIP                            │
│     • Pathologist annotation via TissueLab                          │
│     • XGBoost classifier training                                   │
└─────────────────────────────────────────────────────────────────────┘
                                    ↓
┌─────────────────────────────────────────────────────────────────────┐
│  4. ROI SCORING & RANKING                                           │
│     • Visual diversity (UMAP + median pairwise distance)            │
│     • Cellular diversity (Shannon entropy)                          │
│     • Hybrid score combination                                      │
│     • Non-overlapping ROI selection                                 │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Usage

SpatialFinder has two main components:

1. **Visual Diversity Scoring** (MUSK embeddings) — scripts included in this repository
2. **Cellular Diversity Scoring** (PLIP + active learning) — requires [TissueLab](https://github.com/zhihuanglab/TissueLab)

### Visual Diversity Pipeline (MUSK Only)

This pipeline generates ROI rankings based on morphological diversity using MUSK embeddings:

```bash
# Full pipeline (tiling → embeddings → filtering → ranking)
python scripts/prod_pipeline/run_production_pipeline.py \
    --input_tiff /path/to/tissue_image_cropped.tiff \
    --output_dir_base ./outputs \
    --scoring_method convexhull
```

#### Individual Steps

```bash
# 1. Tile TIFF to Zarr
python scripts/prod_pipeline/tiff_to_zarr_tile_only.py \
    --input_tiff_path /path/to/tissue.tiff \
    --output_zarr_dir ./outputs/tiles \
    --use_tissue_mask

# 2. Generate MUSK Embeddings (requires GPU)
python scripts/prod_pipeline/modal_process_patches.py \
    --tile-zarr-path ./outputs/tiles/tissue_tiles.zarr \
    --embeddings-zarr-path ./outputs/embeddings.zarr

# 3. Filter Background Patches
python scripts/prod_pipeline/filter_patch_embeddings_advanced.py \
    --raw_embeddings_path ./outputs/embeddings.zarr \
    --patch_tiles_path ./outputs/tiles/tissue_tiles.zarr \
    --output_filtered_embeddings_path ./outputs/filtered_embeddings.zarr

# 4. Rank ROIs by Visual Diversity
python scripts/prod_pipeline/analyze_patch_diversity_on_advanced_filtered.py \
    --embeddings_path ./outputs/filtered_embeddings.zarr \
    --scoring_method convexhull
```

### Full Hybrid Pipeline (Visual + Cellular)

The complete SpatialFinder pipeline combines visual diversity with cellular diversity from pathologist-guided annotations. This requires:

1. **Nucleus segmentation** (StarDist via TissueLab)
2. **PLIP embedding extraction** (via TissueLab Model Zoo)
3. **Active learning annotation** (via TissueLab NuClass interface)
4. **Hybrid scoring** (see `scripts/evaluations/prediction_analyzer.py`)

For the full pipeline, we recommend using [TissueLab](https://www.tissuelab.org) directly. Reference implementations for individual steps are available in `server_scripts/`.

---

## Reproducing Paper Results

### Generate Ground Truth Rankings

```bash
# Diversity benchmark
python scripts/evaluations/diversity_analyzer.py \
    --tissue prostate \
    --output_dir ./data/evaluations/prostate

# Tumor benchmark
python scripts/evaluations/tumor_analyzer.py \
    --tissue prostate \
    --output_dir ./data/evaluations/prostate
```

### Run Evaluation Pipeline

```bash
python scripts/evaluations/evaluate_pipeline.py \
    --prediction_file ./outputs/rankings/diversity_ranking.txt \
    --ground_truth_file ./data/evaluations/prostate/ground_truth_diversity.txt \
    --output_dir ./results
```

### Run VLM Baselines (PLIP, CONCH, MUSK)

```bash
python scripts/evaluations/run_vlm_benchmark.py \
    --tissue prostate \
    --benchmark diversity \
    --output_dir ./results/baselines
```

### Run Random Baseline

```bash
python scripts/ablations/run_random_baseline.py \
    --output_dir ./results/random_baseline
```

### Hyperparameter Ablation Studies

```bash
python scripts/ablations/run_hyperparameter_ablation.py \
    --tissue prostate \
    --ablation_type umap_dims \
    --output_dir ./results/ablations
```

### Generate Publication Figures

```bash
python scripts/figures/create_publication_figures.py \
    --input_dir ./data/evaluations \
    --output_dir ./publication_figures
```

---

## Method-to-Code Mapping

| Manuscript Section | Script |
|-------------------|--------|
| **Data Preprocessing** | `utilities/tiff_to_zarr_cropped.py` |
| **Nucleus Segmentation (StarDist)** | `server_scripts/run_stardist_local.py` |
| **PLIP Embeddings** | `scripts/evaluations/run_vlm_benchmark.py` |
| **MUSK Embeddings** | `scripts/prod_pipeline/modal_process_patches.py` |
| **Background Filtering** | `scripts/prod_pipeline/filter_patch_embeddings_advanced.py` |
| **UMAP + Diversity Scoring** | `scripts/prod_pipeline/analyze_patch_diversity_on_advanced_filtered.py`, `scripts/evaluations/prediction_analyzer.py` |
| **Ground Truth (Diversity)** | `scripts/evaluations/diversity_analyzer.py` |
| **Ground Truth (Tumor)** | `scripts/evaluations/tumor_analyzer.py` |
| **Evaluation Metrics** | `scripts/evaluations/evaluate_pipeline.py` |
| **VLM Baselines** | `scripts/evaluations/run_vlm_benchmark.py` |
| **Random Baseline** | `scripts/ablations/run_random_baseline.py` |
| **Hyperparameter Ablation** | `scripts/ablations/run_hyperparameter_ablation.py` |
| **Active Learning Ablation** | `scripts/ablations/run_multi_tissue_ablation.py` |
| **Figure Generation** | `scripts/figures/create_publication_figures.py` |

### Key Hyperparameters

| Parameter | Default | Location |
|-----------|---------|----------|
| UMAP dimensions | 30 | `prediction_analyzer.py` |
| UMAP n_neighbors | 15 | `prediction_analyzer.py` |
| UMAP min_dist | 0.1 | `prediction_analyzer.py` |
| Text score quantile | 0.9 | `prediction_analyzer.py` |
| Text score exponent | 10.0 | `prediction_analyzer.py` |
| Visual/Cellular weight | 0.5 | Configurable |
| XGBoost estimators | 100 | Default |
| XGBoost max_depth | 6 | Default |
| StarDist prob_thresh | 0.3 | `run_stardist_local.py` |
| StarDist nms_thresh | 0.3 | `run_stardist_local.py` |

---

## TissueLab Integration

SpatialFinder's annotation and preprocessing pipeline was developed using **TissueLab**, a co-evolving agentic AI system for medical imaging analysis. Key components that rely on TissueLab include:

### Preprocessing (via TissueLab Model Zoo)
- **Nucleus Segmentation**: StarDist model (`2D_versatile_he`) for detecting cell nuclei
- **PLIP Embedding Extraction**: 512-dimensional embeddings for each nucleus
- **MUSK Embedding Extraction**: 1024-dimensional embeddings for tissue patches

### Annotation Interface (via TissueLab)
- **NuClass**: Cell classification foundation model for H&E
- **Active Learning**: Iterative pathologist-guided refinement
- **XGBoost Classifier Training**: Efficient retraining on new annotations

### Related Repositories

| Repository | Description |
|------------|-------------|
| [TissueLab](https://github.com/zhihuanglab/TissueLab) | Main TissueLab platform for medical imaging analysis |
| [TissueLab Model Zoo](https://github.com/zhihuanglab/Tissuelab-Model-Zoo) | Pre-trained models for segmentation, classification, and embedding |
| [TissueLab SDK](https://github.com/zhihuanglab/TissueLab-SDK) | Python SDK for image processing utilities |

### Server Scripts

The `server_scripts/` directory contains **reference implementations** for running the preprocessing pipeline on an HPC cluster (LSF scheduler). These scripts:

- **Will not work out-of-the-box** without TissueLab infrastructure
- Serve as documentation for the preprocessing workflow
- Can be adapted for your own HPC environment

For a fully integrated experience, we recommend using the [TissueLab platform](https://www.tissuelab.org) directly.

---

## Citation

If you use SpatialFinder in your research, please cite:

```bibtex
@article{spatialfinder2025,
  title={SpatialFinder: Human-in-the-Loop Region Selection for Spatial Transcriptomics},
  author={Xu, Jonathan and Jiang, Michelle and Koga, Shunsuke and Zhang, Nancy and Huang, Zhi},
  journal={bioRxiv},
  year={2025},
  doi={10.1101/2025.08.16.670684},
  url={https://www.biorxiv.org/content/10.1101/2025.08.16.670684}
}
```

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

- [10x Genomics](https://www.10xgenomics.com/) for public Visium HD datasets
- [PLIP](https://github.com/PathologyFoundation/plip) for pathology vision-language model
- [MUSK](https://github.com/lilab-stanford/MUSK) for multimodal transformer
- [StarDist](https://github.com/stardist/stardist) for nucleus segmentation

---

## Contact

For questions or issues, please open a GitHub issue or contact the authors.

