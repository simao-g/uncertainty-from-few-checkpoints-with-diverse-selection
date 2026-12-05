# Shared paths and helpers for the scripts in this folder (task 2.3 in docs/next_steps.md).
# Don't edit this file: the settings are in config.sh.

SPTD_SLURM_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$SPTD_SLURM_DIR/config.sh"

SPTD_ENV="$SPTD_ROOT/sptd_env"       # Python environment (setup.sh)
SPTD_DATASETS="$SPTD_ROOT/datasets"  # all the datasets (setup.sh)
SPTD_RESULTS="$SPTD_ROOT/results"    # one folder per training run, plus W&B's offline logs
SPTD_LOGS="$SPTD_ROOT/logs"          # SLURM job logs
SPTD_TIMING="$SPTD_ROOT/timing"      # timing jobs (timing.sh)

# Files that setup.sh downloads for the main runs, in torchvision's layout.
SPTD_DATASET_FILES=(cifar-10-batches-py cifar-100-python train_32x32.mat test_32x32.mat)

# A file or folder that exists only once a dataset is fully downloaded and extracted.
sptd_dataset_file() {
    case $1 in
        cifar10) echo cifar-10-batches-py ;;
        cifar100) echo cifar-100-python ;;
        svhn) echo test_32x32.mat ;;
        fashionmnist) echo FashionMNIST/raw/t10k-labels-idx1-ubyte ;;
        gtsrb) echo gtsrb/GTSRB/Final_Test/Images ;;  # a failed download leaves gtsrb/ empty
        food) echo food-101/meta/test.json ;;          # moved into place only once complete (setup.sh)
        cars) echo stanford_cars/devkit/cars_meta.mat ;; # devkit is moved into place last (cars_from_wayback.py)
    esac
}

sptd_check_config() {
    if [[ $SPTD_ROOT != /* ]]; then
        echo "SPTD_ROOT must be an absolute path, but it is \"$SPTD_ROOT\" (see config.sh)." >&2
        return 1
    fi
}

sptd_check_setup() {
    sptd_check_config
    if [[ ! -x "$SPTD_ENV/bin/python" ]]; then
        echo "No Python environment in $SPTD_ENV: run experiments/slurm/setup.sh first." >&2
        return 1
    fi
    local f
    for f in "${SPTD_DATASET_FILES[@]}"; do
        if [[ ! -e "$SPTD_DATASETS/$f" ]]; then
            echo "$SPTD_DATASETS/$f is missing: run experiments/slurm/setup.sh first." >&2
            return 1
        fi
    done
}

# Start of every job: check the setup, use the environment, record where and with which code the
# job runs, and run one GPU kernel, so a PyTorch build without kernels for this GPU fails now,
# not hours later. Jobs run in sptd_code/ (submit.sh sets that).
sptd_setup_job() {
    sptd_check_setup
    if [[ ! -f main.py ]]; then
        echo "Jobs must run in sptd_code/; submit them with experiments/slurm/submit.sh." >&2
        return 1
    fi
    export PATH="$SPTD_ENV/bin:$PATH"

    local commit
    if commit=$(git -C .. rev-parse --short HEAD 2>/dev/null); then
        git -C .. diff --quiet HEAD -- sptd_code 2>/dev/null ||
            commit="$commit, with uncommitted changes in sptd_code/"
    else
        commit="unknown (not a git checkout)"
    fi
    echo "Job ${SLURM_JOB_ID:-none} on $(hostname), started $(date '+%Y-%m-%d %H:%M:%S')"
    echo "Code: commit $commit"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
    python - <<'EOF'
import torch

assert torch.cuda.is_available(), "PyTorch sees no GPU"
name = torch.cuda.get_device_name(0)
major, minor = torch.cuda.get_device_capability(0)
print(f"PyTorch {torch.__version__} on {name} (sm_{major}{minor}), built for {' '.join(torch.cuda.get_arch_list())}")
conv = torch.nn.Conv2d(3, 8, 3).cuda()
conv(torch.randn(4, 3, 32, 32, device="cuda")).sum().item()
print("GPU check passed")
EOF
}

# One training run, with the settings of the seed-42 run (docs/report/setup.md). They are written
# out so they don't depend on main.py's defaults; they also appear in the results folder's name.
# Food-101 and Stanford Cars decode 224x224 JPEGs, so they get 8 data-loading workers, one per CPU
# the jobs ask for, instead of 4 (task 5.3). That makes loading faster, and changes which random
# augmentation each image gets (each worker draws its own), as a different seed would.
# Usage: sptd_run DATASET SEED EPOCHS RESULTS_DIR
sptd_run() {
    local dataset=$1 seed=$2 epochs=$3 results=$4 workers=4
    if [[ $dataset == food || $dataset == cars ]]; then
        workers=8
    fi
    mkdir -p "$results"
    WANDB_MODE=offline WANDB_DIR="$results" python main.py \
        --sc-method nntd --dataset "$dataset" --seed "$seed" --epochs "$epochs" \
        --lr 0.01 --momentum 0.9 --weight-decay 0.0001 --train-batch 128 \
        --schedule-interval 25 --schedule-gamma 0.5 --beta-entropy 0.01 \
        --val-frac 0.1 --batch-checkpoint-freq 50 --nntd-k 3 \
        --workers "$workers" --gpu-id 0 --require-gpu \
        --dataset-path "$SPTD_DATASETS/" --base-results-path "$results/"
}
