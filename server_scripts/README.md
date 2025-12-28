# Server Scripts (Reference Implementations)

These scripts are **reference implementations** for running the preprocessing pipeline on an HPC cluster.

**Important**: These scripts will NOT work out-of-the-box. They depend on:
- [TissueLab](https://github.com/zhihuanglab/TissueLab) infrastructure
- [TissueLab Model Zoo](https://github.com/zhihuanglab/Tissuelab-Model-Zoo) for model implementations
- HPC-specific configurations (LSF scheduler, GPU queues)

## Scripts Included

| Script | Purpose |
|--------|---------|
| `prepare_tile_zarr.py` | Tile WSI into Zarr format for batch processing |
| `local_process_patches.py` | Generate MUSK embeddings locally |
| `analyze_patch_diversity_local.py` | Compute diversity scores from embeddings |
| `perform_crop_for_stardist.py` | Crop tissue region for segmentation |
| `run_stardist_local.py` | Orchestrate StarDist segmentation jobs |
| `run_local_analysis_pipeline.sh` | Example pipeline script |
| `submit_stardist_job.sh` | Example LSF job submission |

## Adapting for Your Environment

1. Update `CONDA_BASE_PATH` and `CONDA_ENV_NAME` environment variables
2. Modify LSF queue names for your HPC system
3. Adjust memory and GPU requirements as needed

For the full preprocessing pipeline, we recommend using TissueLab directly.
