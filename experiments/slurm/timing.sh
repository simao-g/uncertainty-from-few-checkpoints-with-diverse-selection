#!/bin/bash
#SBATCH --partition=normal
#SBATCH --qos=gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=sptd-timing
#
# Timing job: times 1-epoch and 3-epoch runs of each dataset it is given, with the real runs'
# settings, and estimates how long 100 epochs take against the 12-hour job limit. Submit it with
#   experiments/slurm/submit.sh timing         SVHN (the largest of the first three) and CIFAR-10 (task 2.3)
#   experiments/slurm/submit.sh timing-large   Food-101 and Stanford Cars (task 5.3), with 4 hours
# which runs it once on each GPU type. CIFAR-100 costs the same as CIFAR-10 (same number and size of
# images). Its results go to $SPTD_ROOT/timing/, not to the results.
set -euo pipefail

datasets=("$@")
[[ ${#datasets[@]} -gt 0 ]] || datasets=(svhn cifar10)

source ../experiments/slurm/common.sh
sptd_setup_job

out="$SPTD_TIMING/job${SLURM_JOB_ID:-none}"
mkdir -p "$out"
declare -A seconds
for dataset in "${datasets[@]}"; do
    for epochs in 1 3; do
        log="$out/${dataset}_${epochs}epochs.log"
        start=$(date +%s)
        if ! sptd_run "$dataset" 42 "$epochs" "$out/results" >"$log" 2>&1; then
            echo "The $dataset run with $epochs epoch(s) failed; see $log" >&2
            exit 1
        fi
        seconds[$dataset,$epochs]=$(($(date +%s) - start))
        echo "$dataset, $epochs epoch(s): ${seconds[$dataset,$epochs]} s"
    done
done
rm -rf "$out/results"  # keep only the logs

# The 3-epoch run takes 2 epochs longer than the 1-epoch run; the rest (loading the data, the
# final evaluation) is the same in both, so 100 epochs take about t1 + 99 * (t3 - t1) / 2.
# A job can train for about 11 of its 12 hours (the rest: startup, and the epoch a stop cuts short).
echo
echo "Estimated time of a 100-epoch run (job limit: 12 h):"
gpu_hours=0
for dataset in "${datasets[@]}"; do
    t1=${seconds[$dataset,1]} t3=${seconds[$dataset,3]}
    line=$(awk -v d="$dataset" -v t1="$t1" -v t3="$t3" 'BEGIN {
        h = (t1 + 99 * (t3 - t1) / 2) / 3600
        verdict = h <= 10.5 ? "fits in one job" : (h < 11 ? "TIGHT for one job" : "needs " int(h / 11) + 1 " jobs per run")
        printf "%.2f|  %-8s %5.0f s per epoch -> %5.1f h  %s", h, d, (t3 - t1) / 2, h, verdict }')
    echo "${line#*|}"
    gpu_hours=$(awk -v a="$gpu_hours" -v h="${line%%|*}" 'BEGIN { print a + 3 * h }')
done
for dataset in "${datasets[@]}"; do
    [[ $dataset != cifar10 ]] || echo "  cifar100 costs about the same as cifar10"
    [[ $dataset != food ]] || echo "  Food-101: set SPTD_FOOD_JOBS in config.sh to the number of jobs per run above"
done
# 3 seeds of each dataset timed; 2 run at a time.
awk -v g="$gpu_hours" -v n="${#datasets[@]}" 'BEGIN {
    printf "3 seeds of each of the %d datasets above: about %.0f GPU-hours, about %.0f hours with 2 running at a time\n", n, g, g / 2 }'
echo "Logs of the timing runs: $out"
