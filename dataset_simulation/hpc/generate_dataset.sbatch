#!/bin/bash
#SBATCH --job-name=hav-dataset
#SBATCH --array=0-99
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=logs/dataset_%A_%a.out

set -euo pipefail

REPO=/path/to/hierarchical-active-vision
OBJECTS=/path/to/blend_objects
OUTPUT=/scratch/$USER/hav_dataset
CHUNK_SIZE=100
START=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE))
END=$((START + CHUNK_SIZE))

cd "$REPO"
source /path/to/conda.sh
conda activate hav-simulation

python dataset_simulation/generate_dataset.py \
  --objects-dir "$OBJECTS" \
  --output-root "$OUTPUT" \
  --start "$START" \
  --end "$END" \
  --seed 0 \
  --gpu 0 \
  --clean-output
