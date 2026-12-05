#!/bin/bash
# Submits the SPTD jobs (task 2.3 in docs/next_steps.md). Run it on the cluster's login node,
# from any folder:
#   experiments/slurm/submit.sh timing              2 short timing jobs, one per GPU type (first)
#   experiments/slurm/submit.sh all                 the 9 runs: CIFAR-10, SVHN, CIFAR-100 x seeds 42-44
#   experiments/slurm/submit.sh extra               the 6 extra runs (Phase 5): FashionMNIST, GTSRB x seeds 42-44
#   experiments/slurm/submit.sh timing-large        2 timing jobs for Food-101 and Stanford Cars (task 5.3, first)
#   experiments/slurm/submit.sh large               the 6 runs of task 5.3: Food-101, Stanford Cars x seeds 42-44
#   experiments/slurm/submit.sh svhn:43 cifar10:44  chosen runs, e.g. to resume one that stopped
# Each Food-101 run gets SPTD_FOOD_JOBS chained jobs (config.sh); every other run gets one.
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
repo=$(cd "$SPTD_SLURM_DIR/../.." && pwd)

usage() {
    sed -n '4,9p' "${BASH_SOURCE[0]}" | sed 's/^#/usage:/' >&2
    exit 1
}

# Usage: submit JOB_NAME GRES [SBATCH OPTIONS...] SCRIPT [SCRIPT ARGUMENTS...]; prints the job id.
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

# Usage: check_downloaded DATASET...; stops if one of them isn't on disk.
check_downloaded() {
    local dataset f
    for dataset in "$@"; do
        f="$SPTD_DATASETS/$(sptd_dataset_file "$dataset")"
        [[ -e $f ]] || {
            echo "$dataset isn't downloaded ($f is missing): run experiments/slurm/setup.sh first." >&2
            exit 1
        }
    done
}

[[ $# -ge 1 ]] || usage
sptd_check_setup
mkdir -p "$SPTD_LOGS"

if [[ $1 == timing || $1 == timing-large ]]; then
    [[ $# -eq 1 ]] || usage
    # timing.sh times SVHN and CIFAR-10 by default; Food-101 takes longer, hence the 4 hours.
    options=() datasets=()
    if [[ $1 == timing-large ]]; then
        options=(--time=04:00:00) datasets=(food cars)
        check_downloaded "${datasets[@]}"
    fi
    check_queue 2
    for gpu in L40S H100; do
        id=$(submit "sptd-$1-$gpu" "gpu:$gpu:1" ${options[@]+"${options[@]}"} "$SPTD_SLURM_DIR/timing.sh" \
            ${datasets[@]+"${datasets[@]}"})
        echo "Timing job on $gpu: $id, log $SPTD_LOGS/sptd-$1-$gpu-$id.out"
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
elif [[ $1 == large ]]; then
    [[ $# -eq 1 ]] || usage
    # A Food-101 run takes much longer than a Stanford Cars one: with 2 GPUs, one works through
    # Food-101 seed 42 while the other does the three Stanford Cars runs, then Food-101 seed 43.
    runs=(food:42 cars:42 cars:43 cars:44 food:43 food:44)
else
    runs=("$@")
fi
for run in "${runs[@]}"; do
    [[ $run =~ ^(cifar10|cifar100|svhn|fashionmnist|gtsrb|food|cars):[0-9]+$ ]] || {
        echo "Not a run: $run (expected DATASET:SEED, with DATASET cifar10, cifar100, svhn, fashionmnist, gtsrb, food or cars)" >&2
        exit 1
    }
    check_downloaded "${run%%:*}"
done
[[ $SPTD_FOOD_JOBS =~ ^[1-9][0-9]*$ ]] || {
    echo "SPTD_FOOD_JOBS must be a positive number (config.sh), but it is \"$SPTD_FOOD_JOBS\"." >&2
    exit 1
}
jobs=0
for run in "${runs[@]}"; do
    if [[ ${run%%:*} == food ]]; then jobs=$((jobs + SPTD_FOOD_JOBS)); else jobs=$((jobs + 1)); fi
done
check_queue "$jobs"

gres="gpu:1"
[[ -z $SPTD_GPU_TYPE ]] || gres="gpu:$SPTD_GPU_TYPE:1"
for run in "${runs[@]}"; do
    dataset=${run%%:*} seed=${run##*:}
    chain=1
    [[ $dataset != food ]] || chain=$SPTD_FOOD_JOBS
    previous=""
    for ((j = 1; j <= chain; j++)); do
        # Each job of a chain starts when the one before ends, however it ends (afterany).
        dependency=()
        [[ -z $previous ]] || dependency=(--dependency="afterany:$previous")
        id=$(submit "sptd-$dataset-s$seed" "$gres" ${dependency[@]+"${dependency[@]}"} \
            "$SPTD_SLURM_DIR/train.sh" "$dataset" "$seed")
        if ((chain == 1)); then
            echo "$dataset, seed $seed: job $id, log $SPTD_LOGS/sptd-$dataset-s$seed-$id.out"
        else
            echo "$dataset, seed $seed, job $j of $chain: $id, log $SPTD_LOGS/sptd-$dataset-s$seed-$id.out"
        fi
        previous=$id
    done
done
echo "Check the queue with: squeue -u $USER"
