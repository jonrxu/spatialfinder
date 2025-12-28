#!/bin/bash
# This script generates and submits an LSF job to run the full local analysis pipeline.
# It should be run from the 'server_scripts' directory.

# Exit immediately if a command exits with a non-zero status.
# Print each command to the terminal before executing it.
set -euxo pipefail

# --- Navigate to Project Root ---
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
PROJECT_ROOT=$(dirname "$SCRIPT_DIR")
cd "$PROJECT_ROOT"
echo "Working directory set to project root: $(pwd)"

# --- LSF Job Configuration ---
BSUB_JOB_NAME="visium_local_pipeline"
BSUB_JOB_SCRIPT_DIR="${PROJECT_ROOT}/server_scripts/pipeline_job_scripts"
BSUB_JOB_LOG_DIR="${PROJECT_ROOT}/pipeline_logs/local_pipeline_bsub_logs"
BSUB_QUEUE="gpu1"
BSUB_MEMORY_MB="64000" # Increased memory for the whole pipeline
BSUB_GPU_OPTIONS="#BSUB -gpu \"num=1:mode=exclusive_process:gmem=16000\""

# --- Python Environment Configuration ---
# IMPORTANT: Update these paths for your system
CONDA_BASE_PATH="${CONDA_BASE_PATH:-$HOME/miniconda3}"  # Default to ~/miniconda3
CONDA_ENV_NAME="${CONDA_ENV_NAME:-spatialfinder}"

# --- Input Data Configuration ---
# IMPORTANT: Update these paths to your Visium HD data location
# Download from: https://www.10xgenomics.com/datasets
WSI_PATH="${WSI_PATH:-/path/to/your/tissue_image.tif}"
TISSUE_POS_PATH="${TISSUE_POS_PATH:-/path/to/your/tissue_positions.parquet}"
SCALEFACTORS_PATH="${SCALEFACTORS_PATH:-/path/to/your/scalefactors_json.json}"

# --- Output Data Configuration (relative to project root) ---
OUTPUT_DIR="visium_data"
OUTPUT_ZARR_NAME="Visium_HD_crop_tiles"
FIGURES_DIR="figures"

# --- Prepare for Job Submission ---
echo "Ensuring models directory is a Python package..."
touch "${PROJECT_ROOT}/models/__init__.py"

echo "Creating directories for job scripts and logs..."
mkdir -p "${BSUB_JOB_SCRIPT_DIR}"
mkdir -p "${BSUB_JOB_LOG_DIR}"

# --- Generate the BSUB Job Script ---
job_script_filename="${BSUB_JOB_NAME}_$(date +%s).sh"
job_script_path="${BSUB_JOB_SCRIPT_DIR}/${job_script_filename}"
bsub_log_out="${BSUB_JOB_LOG_DIR}/${BSUB_JOB_NAME}.out"
bsub_log_err="${BSUB_JOB_LOG_DIR}/${BSUB_JOB_NAME}.err"

echo "Generating LSF job script at: ${job_script_path}"

# Use a HEREDOC to create the script that will be submitted to LSF
cat <<EOF > "${job_script_path}"
#!/bin/bash
#BSUB -J ${BSUB_JOB_NAME}
#BSUB -o ${bsub_log_out}
#BSUB -e ${bsub_log_err}
#BSUB -q ${BSUB_QUEUE}
#BSUB -M ${BSUB_MEMORY_MB}
${BSUB_GPU_OPTIONS}

# Fail fast and print commands
set -euxo pipefail

# --- Environment Setup ---
# Set project root for execution within the job
cd "${PROJECT_ROOT}"
echo "Job starting in directory: \$(pwd) on host \$(hostname)"

# 1. Purge system modules to prevent conflicts
echo "Purging system modules..."
module purge

# 2. Initialize Conda
echo "Initializing Conda..."
source "${CONDA_BASE_PATH}/etc/profile.d/conda.sh"

# 3. Activate the correct Conda environment
echo "Activating Conda environment: ${CONDA_ENV_NAME}"
conda activate "${CONDA_ENV_NAME}"

# 4. Set LD_LIBRARY_PATH to prioritize Conda's libraries
# This is crucial for resolving conflicts with system-level CUDA/cuDNN libraries.
CONDA_ENV_PATH=\$(conda info --base)/envs/${CONDA_ENV_NAME}
export LD_LIBRARY_PATH=\${CONDA_ENV_PATH}/lib:\$LD_LIBRARY_PATH
echo "Updated LD_LIBRARY_PATH: \$LD_LIBRARY_PATH"


# --- Environment Diagnostics ---
echo "--- DIAGNOSTICS ---"
echo "Python path: \$(which python)"
echo "PyTorch and CUDA version info:"
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'PyTorch CUDA version: {torch.version.cuda}'); print(f'Is CUDA available to PyTorch: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}')"
echo "NVIDIA SMI:"
nvidia-smi
echo "--- END DIAGNOSTICS ---"


# --- Pipeline Execution ---

echo "---"
echo "STEP 1: Preparing tiled Zarr store from WSI..."
echo "---"
python server_scripts/prepare_tile_zarr.py \\
    --wsi_path "${WSI_PATH}" \\
    --tissue_positions_path "${TISSUE_POS_PATH}" \\
    --scalefactors_path "${SCALEFACTORS_PATH}" \\
    --output_zarr_dir "${OUTPUT_DIR}" \\
    --output_zarr_name "${OUTPUT_ZARR_NAME}" \\
    --save_intermediate_crop

echo "---"
echo "STEP 2: Generating patch embeddings with MUSK model..."
echo "---"
python server_scripts/local_process_patches.py

echo "---"
echo "STEP 3: Analyzing patch diversity..."
echo "---"
python server_scripts/analyze_patch_diversity_local.py

echo "---"
echo "Pipeline finished successfully."
echo "---"

EOF

# --- Submit the Job to LSF ---
chmod +x "${job_script_path}"
echo "Submitting job to LSF..."
bsub < "${job_script_path}"

echo "--------------------------------------------------------------------"
echo "Job submission complete."
echo "Monitor the job with 'bjobs' or check logs:"
echo "Output log: ${bsub_log_out}"
echo "Error log:  ${bsub_log_err}"
echo "--------------------------------------------------------------------" 