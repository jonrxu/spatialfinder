import os
import argparse
import sys
import logging
import torch
import zarr
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel
from conch.open_clip_custom import create_model_from_pretrained, tokenize, get_tokenizer
import umap
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)
logger = logging.getLogger(__name__)
def load_vlm(model_name: str, device: str, hf_auth_token: str = None):
    """Loads the specified Vision-Language Model (VLM)."""
    logger.info(f"Loading VLM: {model_name}...")
    if model_name == 'plip':
        model = CLIPModel.from_pretrained("vinid/plip").to(device)
        processor = CLIPProcessor.from_pretrained("vinid/plip")
        return model, processor
    elif model_name == 'conch':
        model, processor = create_model_from_pretrained(
            'conch_ViT-B-16', 
            "hf_hub:MahmoodLab/conch", 
            hf_auth_token=hf_auth_token,
            device=device
        )
        return model, processor
    else:
        raise ValueError(f"Unknown model: {model_name}")

def generate_embeddings(model, processor, patch_zarr_path: str, output_path: str, model_name: str, device: str):
    """Generates and saves embeddings for all patches in a Zarr store."""
    logger.info(f"Generating embeddings for patches in {patch_zarr_path}")
    
    patch_store = zarr.open(patch_zarr_path, mode='r')
    
    # Get embedding dim from a test patch
    if model_name == 'plip':
        embedding_dim = 512 # PLIP's embedding dim is fixed
    elif model_name == 'conch':
        test_img = Image.fromarray(patch_store[0, 0])
        test_input = processor(test_img).unsqueeze(0).to(device)
        with torch.no_grad():
            test_embedding = model.encode_image(test_input)
        embedding_dim = test_embedding.shape[1]

    embeddings_zarr = zarr.open(
        output_path, 
        mode='w', 
        shape=(patch_store.shape[0], patch_store.shape[1], embedding_dim), 
        chunks=(64, 64, None), 
        dtype='float32'
    )

    with torch.no_grad():
        for r in tqdm(range(patch_store.shape[0]), desc="Processing patch rows"):
            for c in range(patch_store.shape[1]):
                patch_img_np = patch_store[r, c]
                patch_img = Image.fromarray(patch_img_np)
                
                if model_name == 'plip':
                    inputs = processor(images=patch_img, return_tensors="pt").to(device)
                    image_features = model.get_image_features(**inputs)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    embeddings_zarr[r, c, :] = image_features.cpu().numpy().squeeze()
                elif model_name == 'conch':
                    image_input = processor(patch_img).unsqueeze(0).to(device)
                    image_features = model.encode_image(image_input)
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    embeddings_zarr[r, c, :] = image_features.cpu().numpy().squeeze()

    logger.info(f"Embeddings saved to {output_path}")
def analyze_diversity(embeddings_path: str, output_dir: str):
    """Analyzes diversity of embeddings using a sliding window with UMAP."""
    logger.info("Starting diversity analysis with UMAP...")
    
    embeddings = zarr.open(embeddings_path, mode='r')
    grid_shape = (embeddings.shape[0], embeddings.shape[1])
    
    # Flatten all embeddings for a global UMAP fit, but handle case where there are no embeddings
    all_embeddings_flat = embeddings[:].reshape(-1, embeddings.shape[2])
    if all_embeddings_flat.shape[0] == 0:
        logger.warning("No embeddings found in the zarr store. Skipping diversity analysis.")
        # Create an empty ranking file to prevent downstream errors
        output_ranking_file = os.path.join(output_dir, 'diversity_ranking.txt')
        with open(output_ranking_file, 'w') as f:
            f.write("Rank | Coordinate | Diversity Score (UMAP Median Pairwise Distance)\n")
            f.write("------------------------------------------------------------\n")
            f.write("No embeddings found to rank.\n")
        return

    patch_coords = np.array([(r, c) for r in range(grid_shape[0]) for c in range(grid_shape[1])])
    
    # Reduce UMAP components if number of samples is too low
    n_samples = all_embeddings_flat.shape[0]
    n_components = min(30, n_samples - 1)
    if n_components < 2:
        logger.warning(f"Cannot run UMAP with n_components={n_components} (requires at least 2). Skipping diversity analysis.")
        # Create an empty ranking file
        output_ranking_file = os.path.join(output_dir, 'diversity_ranking.txt')
        with open(output_ranking_file, 'w') as f:
            f.write("Not enough data for UMAP.\n")
        return
        
    logger.info(f"Fitting global UMAP to {n_components} dimensions...")
    reducer = umap.UMAP(n_components=n_components, random_state=42, n_neighbors=min(15, n_samples - 1), min_dist=0.1)
    all_reduced_embeddings = reducer.fit_transform(all_embeddings_flat)
    
    logger.info("Creating map from coordinates to pre-computed reduced embeddings for fast lookup...")
    coord_to_reduced_embedding = {tuple(p): emb for p, emb in zip(patch_coords, all_reduced_embeddings)}

    scores = {}
    window_size = 8

    for r_start in tqdm(range(grid_shape[0] - window_size + 1), desc="UMAP Diversity Scan"):
        for c_start in range(grid_shape[1] - window_size + 1):
            window_reduced_points = []
            for r_offset in range(window_size):
                for c_offset in range(window_size):
                    coord = (r_start + r_offset, c_start + c_offset)
                    if coord in coord_to_reduced_embedding:
                        window_reduced_points.append(coord_to_reduced_embedding[coord])
            
            if len(window_reduced_points) < 2:
                scores[(r_start, c_start)] = 0.0
                continue

            from scipy.spatial.distance import pdist
            reduced_points_np = np.array(window_reduced_points)
            distances = pdist(reduced_points_np, 'euclidean')
            score = np.median(distances) if distances.size > 0 else 0.0
            scores[(r_start, c_start)] = score
            
    # Rank and save results
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    
    output_ranking_file = os.path.join(output_dir, 'diversity_ranking.txt')
    with open(output_ranking_file, 'w') as f:
        f.write("Rank | Coordinate | Diversity Score (UMAP Median Pairwise Distance)\n")
        f.write("------------------------------------------------------------\n")
        for i, (coord, score) in enumerate(sorted_scores):
            f.write(f"Rank {i+1}. Coord: {str(coord)}, Score: {score:.4f}\n")
            
    logger.info(f"Diversity analysis complete. Ranking saved to {output_ranking_file}")

def analyze_tumor_presence(model, processor, embeddings_path: str, output_dir: str, model_name: str, device: str, args):
    """Analyzes tumor presence using text-embedding similarity."""
    logger.info("Starting tumor presence analysis...")

    embeddings = zarr.open(embeddings_path, mode='r')
    grid_shape = (embeddings.shape[0], embeddings.shape[1])
    text_embedding = None

    # 1. Get text embedding for "tumor"
    if model_name == 'plip':
        text_inputs = processor(text=["tumor"], return_tensors="pt").to(device)
        text_features = model.get_text_features(**text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        text_embedding = text_features.cpu().detach().numpy()
    elif model_name == 'conch':
        tokenizer = get_tokenizer()
        text_inputs = tokenize(tokenizer=tokenizer, texts=["tumor"]).to(device)
        text_features = model.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        text_embedding = text_features.cpu().detach().numpy()
    
    # 2. Calculate cosine similarity for all patches
    patch_coords = np.array([(r, c) for r in range(grid_shape[0]) for c in range(grid_shape[1])])
    all_embeddings = embeddings[:]
    
    # Handle empty embeddings case
    if all_embeddings.size == 0:
        logger.warning("No embeddings found. Skipping tumor presence analysis.")
        output_ranking_file = os.path.join(output_dir, 'tumor_ranking.txt')
        with open(output_ranking_file, 'w') as f:
            f.write("No embeddings to analyze.\n")
        return

    norm_raw_embeddings = all_embeddings / np.linalg.norm(all_embeddings, axis=2, keepdims=True)
    cosine_similarities = norm_raw_embeddings.reshape(-1, norm_raw_embeddings.shape[2]) @ text_embedding.T
    coord_to_text_score = {tuple(p): s for p, s in zip(patch_coords, cosine_similarities.flatten())}

    # 3. Sliding window to get region scores
    scores = {}
    window_size = 8
    for r_start in tqdm(range(grid_shape[0] - window_size + 1), desc="Tumor Analysis Scan"):
        for c_start in range(grid_shape[1] - window_size + 1):
            window_scores = [coord_to_text_score.get((r_start + r, c_start + c), 0.0) for r in range(window_size) for c in range(window_size)]
            
            if not any(s is not None for s in window_scores):
                scores[(r_start, c_start)] = 0.0
                continue
            
            window_scores = [s for s in window_scores if s is not None]
            if args.text_score_agg_method == 'mean':
                scores[(r_start, c_start)] = np.mean(window_scores)
            elif args.text_score_agg_method == 'max':
                scores[(r_start, c_start)] = np.max(window_scores)
            elif args.text_score_agg_method == 'quantile':
                scores[(r_start, c_start)] = np.quantile(window_scores, args.text_score_agg_quantile)
            elif args.text_score_agg_method == 'sum_top_k':
                top_k_scores = sorted(window_scores, reverse=True)[:args.text_score_top_k]
                scores[(r_start, c_start)] = np.sum(top_k_scores)

    if args.text_score_exponent != 1.0:
        for coord, score in scores.items():
            scores[coord] = score ** args.text_score_exponent
            
    # 4. Rank and save results
    sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    
    output_ranking_file = os.path.join(output_dir, 'tumor_ranking.txt')
    with open(output_ranking_file, 'w') as f:
        f.write("Rank | Coordinate | Tumor Similarity Score\n")
        f.write("----------------------------------------------------------\n")
        for i, (coord, score) in enumerate(sorted_scores):
            f.write(f"Rank {i+1}. Coord: {str(coord)}, Score: {score:.4f}\n")
            
    logger.info(f"Tumor presence analysis complete. Ranking saved to {output_ranking_file}")

def main():
    parser = argparse.ArgumentParser(description="Run VLM benchmark for diversity and tumor presence.")
    parser.add_argument("--data_dir", required=True, help="Path to the directory containing patch_tiles.zarr.")
    parser.add_argument("--output_dir", required=True, help="Directory to save outputs.")
    parser.add_argument("--model", required=True, choices=['plip', 'conch'], help="VLM to use for benchmarking.")
    parser.add_argument("--force_embedding_generation", action='store_true', help="Force regeneration of embeddings even if they exist.")
    parser.add_argument("--hf_auth_token", type=str, default=None, help="Hugging Face authentication token for models like CONCH.")
    
    # Arguments to mirror gated_unified_analyzer.py
    parser.add_argument("--text_score_agg_method", type=str, default="quantile", choices=["mean", "max", "quantile", "sum_top_k"], help="Aggregation method for text-based scoring in a window.")
    parser.add_argument("--text_score_agg_quantile", type=float, default=0.9, help="Quantile to use if --text_score_agg_method is 'quantile'.")
    parser.add_argument("--text_score_top_k", type=int, default=5, help="The number of top patches to sum if --text_score_agg_method is 'sum_top_k'.")
    parser.add_argument("--text_score_exponent", type=float, default=10.0, help="Apply a power transformation to the text scores to enhance contrast.")
    
    # New arguments to skip specific analyses
    parser.add_argument("--skip_diversity_analysis", action='store_true', help="If set, skips the diversity analysis part.")
    parser.add_argument("--skip_tumor_analysis", action='store_true', help="If set, skips the tumor analysis part.")

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. Load VLM
    model, processor = load_vlm(args.model, device, hf_auth_token=args.hf_auth_token)
    
    # 2. Generate Embeddings
    patch_zarr_path = os.path.join(args.data_dir, 'patch_tiles.zarr')
    embedding_output_path = os.path.join(args.output_dir, f'{args.model}_embeddings.zarr')
    
    embedding_exists = os.path.exists(embedding_output_path)
    if not embedding_exists or args.force_embedding_generation:
        if embedding_exists:
            logger.info("Forcing embedding generation as requested. Overwriting existing file.")
        generate_embeddings(model, processor, patch_zarr_path, embedding_output_path, args.model, device)
    else:
        logger.info(f"Using existing embeddings from {embedding_output_path}. Use --force_embedding_generation to overwrite.")

    # 3. Run Analyses
    if not args.skip_diversity_analysis:
        diversity_output_dir = os.path.join(args.output_dir, 'diversity_analysis')
        os.makedirs(diversity_output_dir, exist_ok=True)
        analyze_diversity(embedding_output_path, diversity_output_dir)
    
    if not args.skip_tumor_analysis:
        tumor_output_dir = os.path.join(args.output_dir, 'tumor_analysis')
        os.makedirs(tumor_output_dir, exist_ok=True)
        analyze_tumor_presence(model, processor, embedding_output_path, tumor_output_dir, args.model, device, args)
    
    logger.info("Benchmarking pipeline complete.")
if __name__ == "__main__":
    main() 