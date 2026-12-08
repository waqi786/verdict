#!/bin/bash
# One job for the remaining 20-dataset steps: local Qwen2.5-1.5B hold-out, then official Deequ suggestions.
# Fill in the four values in CAPS before running. Submit from the login node with sbatch only.
#SBATCH --job-name=verdict-20ds
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_CPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=/home/YOUR_USER/smalldq/logs/verdict-20ds-%j.out

set -euo pipefail
REPO=/home/YOUR_USER/smalldq
MODEL_DIR=/home/YOUR_USER/models
mkdir -p "$REPO/logs" "$MODEL_DIR"
cd "$REPO"

# Environment (module names differ per cluster; adjust)
module load python || true
module load java || true
python3 -m venv "$REPO/.venv-20ds"
source "$REPO/.venv-20ds/bin/activate"
pip install -q numpy pandas scipy scikit-learn pyspark==3.5.1 pydeequ==1.4.0 llama-cpp-python

# Model (1.5B Q4_K_M, SHA-256 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e)
GGUF="$MODEL_DIR/qwen2.5-1.5b-instruct-q4_k_m.gguf"
if [ ! -f "$GGUF" ]; then
  curl -L -o "$GGUF" https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
fi
echo "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e  $GGUF" | sha256sum -c -

# Step 1: local LLM hold-out on the 20 datasets (same datasets, samples and errors as the hold-out)
DS=$(python3 -c "from experiments.holdout_is_nocorr import V3_DATASETS; print(' '.join(V3_DATASETS))")
python3 experiments/llm_local_holdout.py --model "$GGUF" --seeds 2 --sizes 50 100 300 \
  --datasets $DS --threads 8 --out "$REPO/results/llm_local_runs_v3_1p5b.csv"

# Step 2: official Deequ suggestions on the same samples (needs internet for the Deequ jar)
python3 experiments/hpc/deequ_official_export.py
echo "done $(date)"
