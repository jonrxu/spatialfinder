# Evaluation Scripts

Core scripts for generating ground truth rankings and evaluating SpatialFinder.

## Ground Truth Generation

| Script | Purpose |
|--------|---------|
| `diversity_analyzer.py` | Generate diversity ground truth rankings from ST data (Shannon entropy) |
| `tumor_analyzer.py` | Generate tumor ground truth rankings from pathologist annotations |

## Evaluation

| Script | Purpose |
|--------|---------|
| `evaluate_pipeline.py` | Compute Spearman ρ, Overlap@K, IoU@K metrics |
| `prediction_analyzer.py` | Compute hybrid scores (visual + cellular diversity) |

## Baselines

| Script | Purpose |
|--------|---------|
| `run_vlm_benchmark.py` | Run VLM baselines (PLIP, CONCH, MUSK-only) |

