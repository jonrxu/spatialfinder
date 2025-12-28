
import os
import argparse
import logging
import pandas as pd
import scanpy as sc
from scipy.io import mmread

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_h5ad_from_mtx(mtx_dir: str, output_path: str):
    """Convert Matrix Market directory (.mtx, .csv, .txt files) to annotated .h5ad file."""
    logger.info(f"Converting: {mtx_dir}")
    
    # --- 1. Find and validate required files ---
    logger.info("Searching for required files in the source directory...")
    
    # Dynamically find the .mtx file
    mtx_files = [f for f in os.listdir(mtx_dir) if f.endswith('.mtx')]
    if not mtx_files:
        raise FileNotFoundError(f"No .mtx file found in directory: {mtx_dir}")
    if len(mtx_files) > 1:
        logger.warning(f"Multiple .mtx files found: {mtx_files}. Using the first one: {mtx_files[0]}")
    
    exp_data_path = os.path.join(mtx_dir, mtx_files[0])
    cells_path = os.path.join(mtx_dir, "Cells.csv")
    genes_path = os.path.join(mtx_dir, "Genes.txt")

    # Validate that all required files exist
    for path in [exp_data_path, cells_path, genes_path]:
        if not os.path.exists(path):
            logger.error(f"Required file not found at: {path}")
            raise FileNotFoundError(f"Could not find required file: {os.path.basename(path)} in {mtx_dir}")
    
    logger.info(f"All required source files found. Using expression data from: {os.path.basename(exp_data_path)}")

    # --- 2. Load the data from files ---
    logger.info("Loading expression data from .mtx file...")
    # The .mtx file is (genes x cells), which is the standard orientation (rows=vars, cols=obs)
    expression_matrix = mmread(exp_data_path).tocsc()

    logger.info("Loading cell metadata from Cells.csv...")
    # We use 'cell_name' as the index to align with the AnnData observations.
    cell_metadata = pd.read_csv(cells_path, index_col="cell_name")

    logger.info("Loading gene names from Genes.txt...")
    gene_names = pd.read_csv(genes_path, header=None)

    # --- 3. Create the AnnData object ---
    logger.info("Assembling AnnData object...")
    
    # The expression matrix columns (cells) should be in the same order as the cell_metadata rows.
    # The .mtx format doesn't store column names, so we assume the order is implicitly the same
    # as the order in Cells.csv. We'll perform a shape check to be sure.
    if expression_matrix.shape[1] != len(cell_metadata):
        raise ValueError(
            f"Mismatch in cell counts! Expression matrix has {expression_matrix.shape[1]} cells, "
            f"but Cells.csv has {len(cell_metadata)} entries."
        )

    if expression_matrix.shape[0] != len(gene_names):
        raise ValueError(
            f"Mismatch in gene counts! Expression matrix has {expression_matrix.shape[0]} genes, "
            f"but Genes.txt has {len(gene_names)} entries."
        )

    # Create the AnnData object
    adata = sc.AnnData(X=expression_matrix.T, obs=cell_metadata) # Transpose X to get (obs x vars)
    adata.var_names = gene_names[0].values
    
    # It's good practice to make var_names unique
    adata.var_names_make_unique()
    
    # --- BEST PRACTICE: Store raw counts, then normalize .X ---
    # Store the raw data in the .raw attribute
    adata.raw = adata.copy()
    logger.info("Stored raw counts in adata.raw")

    # Normalize and log-transform the main .X matrix for visualization and other tasks
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    logger.info("Normalized and log-transformed adata.X")
    
    logger.info("Successfully created AnnData object with:")
    logger.info(f"  - {adata.n_obs} cells (observations)")
    logger.info(f"  - {adata.n_vars} genes (variables)")
    logger.info(f"  - .obs columns: {list(adata.obs.columns)}")

    # --- 4. Save the final .h5ad file ---
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        
    logger.info(f"Saving final reference file to: {output_path}")
    adata.write_h5ad(output_path, compression="gzip")

    logger.info("🎉 Conversion complete! 🎉")


def main():
    parser = argparse.ArgumentParser(description="Convert a directory of scRNA-seq data in Matrix Market format to a single .h5ad file.")
    parser.add_argument("--mtx_dir", required=True, help="Path to the input directory containing an .mtx, Cells.csv, and Genes.txt files.")
    parser.add_argument("--output_file", required=True, help="Path to save the output .h5ad file (e.g., 'colorectal_ref.h5ad').")
    
    args = parser.parse_args()
    
    create_h5ad_from_mtx(args.mtx_dir, args.output_file)

if __name__ == "__main__":
    main() 