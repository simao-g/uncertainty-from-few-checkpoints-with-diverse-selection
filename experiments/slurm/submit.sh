#!/bin/bash
# Submits the SPTD jobs (task 2.3 in docs/next_steps.md). Run it on the cluster's login node,
# from any folder:
#   experiments/slurm/submit.sh timing              2 short timing jobs, one per GPU type (first)
#   experiments/slurm/submit.sh all                 the 9 runs: CIFAR-10, SVHN, CIFAR-100 x seeds 42-44
#   experiments/slurm/submit.sh extra               the 6 extra runs (Phase 5): FashionMNIST, GTSRB x seeds 42-44
#   experiments/slurm/submit.sh svhn:43 cifar10:44  chosen runs, e.g. to resume one that stopped
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
repo=$(cd "$SPTD_SLURM_DIR/../.." && pwd)

usage() {
    sed -n '4,7p' "${BASH_SOURCE[0]}" | sed 's/^#/usage:/' >&2
    exit 1
}

# Usage: submit JOB_NAME GRES SCRIPT [SCRIPT ARGUMENTS...]; prints the job id.
submit() {
    local name=$1 gres=$2
    shift 2
    sbatch --parsable --chdir="$repo/sptd_code" --job-name="$name" --gres="$gres" \
        --output="$SPTD_LOGS/%x-%j.out" "$@"
}

# The QoS accepts at most 10 submitted jobs per user (running or waiting).
check_queue() {
    local new=$1 queued
    queued=$(squeue -h -u "$USER" | wc -l)
    if ((queued + new > 10)); then
        echo "You have $queued jobs in the queue, and the cluster accepts at most 10 per user:" >&2
        echo "submit fewer runs now (for example: submit.sh cifar10:42 svhn:42)." >&2
        exit 1
    fi
}

[[ $# -ge 1 ]] || usage
sptd_check_setup
mkdir -p "$SPTD_LOGS"

if [[ $1 == timing ]]; then
    [[ $# -eq 1 ]] || usage
    check_queue 2
    for gpu in L40S H100; do
        id=$(submit "sptd-timing-$gpu" "gpu:$gpu:1" "$SPTD_SLURM_DIR/timing.sh")
        echo "Timing job on $gpu: $id, log $SPTD_LOGS/sptd-timing-$gpu-$id.out"
    done
    exit 0
fi

if [[ $1 == all ]]; then
    [[ $# -eq 1 ]] || usage
    # One run per dataset first, so every dataset has a finished run early.
    runs=(cifar10:42 svhn:42 cifar100:42 cifar10:43 svhn:43 cifar100:43 cifar10:44 svhn:44 cifar100:44)
elif [[ $1 == extra ]]; then
    [[ $# -eq 1 ]] || usage
    runs=(fashionmnist:42 gtsrb:42 fashionmnist:43 gtsrb:43 fashionmnist:44 gtsrb:44)
else
    runs=("$@")
fi
for run in "${runs[@]}"; do
    [[ $run =~ ^(cifar10|cifar100|svhn|fashionmnist|gtsrb):[0-9]+$ ]] || {
        echo "Not a run: $run (expected DATASET:SEED, with DATASET cifar10, cifar100, svhn, fashionmnist or gtsrb)" >&2
        exit 1
    }
done
for run in "${runs[@]}"; do
    f="$SPTD_DATASETS/$(sptd_dataset_file "${run%%:*}")"
    [[ -e $f ]] || {
        echo "${run%%:*} isn't downloaded ($f is missing): run experiments/slurm/setup.sh first." >&2
        exit 1
    }
done
check_queue "${#runs[@]}"

gres="gpu:1"
[[ -z $SPTD_GPU_TYPE ]] || gres="gpu:$SPTD_GPU_TYPE:1"
for run in "${runs[@]}"; do
    dataset=${run%%:*} seed=${run##*:}
    id=$(submit "sptd-$dataset-s$seed" "$gres" "$SPTD_SLURM_DIR/train.sh" "$dataset" "$seed")
    echo "$dataset, seed $seed: job $id, log $SPTD_LOGS/sptd-$dataset-s$seed-$id.out"
done
echo "Check the queue with: squeue -u $USER"
