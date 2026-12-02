#!/bin/bash
#SBATCH --partition=normal
#SBATCH --qos=gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --job-name=sptd-timing
#
# Timing job (task 2.3 in docs/next_steps.md): times 1-epoch and 3-epoch runs of SVHN (the
# largest dataset) and CIFAR-10, with the real runs' settings, and estimates how long 100 epochs
# take against the 12-hour job limit. CIFAR-100 costs the same as CIFAR-10 (same number and size
# of images). Submit it with
#   experiments/slurm/submit.sh timing
# which runs it once on each GPU type. Its results go to $SPTD_ROOT/timing/, not to the results.
set -euo pipefail

source ../experiments/slurm/common.sh
sptd_setup_job

out="$SPTD_TIMING/job${SLURM_JOB_ID:-none}"
mkdir -p "$out"
declare -A seconds
for dataset in svhn cifar10; do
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
echo
echo "Estimated time of a 100-epoch run (job limit: 12 h):"
declare -A hours
for dataset in svhn cifar10; do
    t1=${seconds[$dataset,1]} t3=${seconds[$dataset,3]}
    hours[$dataset]=$(awk -v t1="$t1" -v t3="$t3" 'BEGIN { printf "%.2f", (t1 + 99 * (t3 - t1) / 2) / 3600 }')
    awk -v d="$dataset" -v t1="$t1" -v t3="$t3" -v h="${hours[$dataset]}" 'BEGIN {
        verdict = h <= 10.5 ? "fits" : (h < 12 ? "TIGHT" : "TOO LONG")
        printf "  %-8s %5.0f s per epoch -> %5.1f h  %s\n", d, (t3 - t1) / 2, h, verdict }'
done
echo "  cifar100 costs about the same as cifar10"
# 3 seeds of SVHN, and 3 each of CIFAR-10 and CIFAR-100 (counted as CIFAR-10); 2 run at a time.
awk -v s="${hours[svhn]}" -v c="${hours[cifar10]}" 'BEGIN { g = 3 * s + 6 * c
    printf "All 9 runs: about %.0f GPU-hours, about %.0f hours with 2 running at a time\n", g, g / 2 }'
echo "Logs of the timing runs: $out"
