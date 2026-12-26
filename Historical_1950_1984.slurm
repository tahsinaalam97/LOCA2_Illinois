#!/bin/bash
#SBATCH --job-name=hist_1950
#SBATCH --partition=node
#SBATCH --nodes=1
#SBATCH --array=0-31%4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --chdir=/data/keeling/a/tahsina2/b/Climate_Impact/Notebooks
#SBATCH --output=/data/keeling/a/tahsina2/b/Climate_Impact/Notebooks/hist_%A_%a.out
#SBATCH --error=/data/keeling/a/tahsina2/b/Climate_Impact/Notebooks/hist_%A_%a.err

set -eo pipefail

source /data/keeling/a/tahsina2/miniconda3/etc/profile.d/conda.sh
conda activate pyWBM
set -u

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /data/keeling/a/tahsina2/b/Climate_Impact/Notebooks
test -r Historical_1950_1984.py
test -r loca2_common.py
echo "Starting historical extension on $(hostname) at $(date)"
srun --ntasks=1 python -u Historical_1950_1984.py "$@"
echo "Finished at $(date)"
