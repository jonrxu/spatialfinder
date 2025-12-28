# Production Pipeline

Main SpatialFinder pipeline scripts.

## Preprocessing

| Script | Purpose |
|--------|---------|
| `tiff_to_zarr_tile_only.py` | Tile WSI into 224×224 patches (Zarr format) |

## Embedding & Filtering

| Script | Purpose |
|--------|---------|
| `modal_process_patches.py` | Extract MUSK embeddings on Modal cloud |
| `filter_patch_embeddings_advanced.py` | Filter background patches using embedding analysis |

## Scoring & Ranking

| Script | Purpose |
|--------|---------|
| `analyze_patch_diversity_on_advanced_filtered.py` | Compute visual diversity scores with UMAP |
| `run_production_pipeline.py` | End-to-end pipeline orchestrator |

