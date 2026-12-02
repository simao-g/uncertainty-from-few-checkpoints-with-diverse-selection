#!/bin/bash
#SBATCH --partition=normal
#SBATCH --qos=gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --job-name=sptd
#
# One SPTD training run of 100 epochs (task 2.3 in docs/next_steps.md). Submit it with
#   experiments/slurm/submit.sh cifar10:42
# which runs it in sptd_code/ and writes the log to $SPTD_ROOT/logs/. If a run is stopped
# (time limit, node failure), submitting it again resumes from its last finished epoch.
set -euo pipefail

dataset=${1:?usage: train.sh DATASET SEED}
seed=${2:?usage: train.sh DATASET SEED}

source ../experiments/slurm/common.sh
sptd_setup_job
echo "Training $dataset, seed $seed, 100 epochs; results in $SPTD_RESULTS"
sptd_run "$dataset" "$seed" 100 "$SPTD_RESULTS"
echo "Finished $(date '+%Y-%m-%d %H:%M:%S')"
