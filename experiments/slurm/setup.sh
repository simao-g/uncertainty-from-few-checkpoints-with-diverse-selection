#!/bin/bash
# One-time setup on the cluster's login node (task 2.3 in docs/next_steps.md): creates the Python
# environment and downloads CIFAR-10, CIFAR-100, SVHN, FashionMNIST and GTSRB into $SPTD_ROOT. Needs internet, not a
# GPU; downloads about 3 GB. Run it again to finish an interrupted setup.
#   experiments/slurm/setup.sh
# PyTorch 2.0.0 needs Python 3.8-3.11. To use a specific interpreter:
#   SPTD_PYTHON=/path/to/python3.10 experiments/slurm/setup.sh
set -euo pipefail

source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
sptd_check_config
mkdir -p "$SPTD_ROOT" || {
    echo "Can't create $SPTD_ROOT: set SPTD_ROOT in config.sh to a folder you can write to." >&2
    exit 1
}
echo "Setting up in $SPTD_ROOT"

if [[ ! -x "$SPTD_ENV/bin/python" ]]; then
    py=${SPTD_PYTHON:-python3}
    version=$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    case $version in
        3.8 | 3.9 | 3.10 | 3.11) ;;
        *)
            echo "$py is Python $version, but PyTorch 2.0.0 needs Python 3.8-3.11." >&2
            echo "Set SPTD_PYTHON to another interpreter (see README.md in this folder)." >&2
            exit 1
            ;;
    esac
    echo "Creating the environment in $SPTD_ENV with Python $version"
    "$py" -m venv "$SPTD_ENV"
fi

# pip's cache and temporary files would otherwise go to home and /tmp, which are small.
export TMPDIR="$SPTD_ROOT/tmp"
mkdir -p "$TMPDIR"
"$SPTD_ENV/bin/pip" install --no-cache-dir -r "$SPTD_SLURM_DIR/requirements_cluster.txt"
rm -rf "$TMPDIR"
"$SPTD_ENV/bin/python" -c "import torch, torchvision, opacus, wandb
print('Environment OK: torch', torch.__version__, '| torchvision', torchvision.__version__, '| wandb', wandb.__version__)"

echo "Downloading the datasets to $SPTD_DATASETS"
"$SPTD_ENV/bin/python" - "$SPTD_DATASETS" <<'EOF'
import sys

from torchvision.datasets import CIFAR10, CIFAR100, GTSRB, SVHN, FashionMNIST

root = sys.argv[1]
for train in (True, False):
    CIFAR10(root, train=train, download=True)
    CIFAR100(root, train=train, download=True)
for split in ("train", "test"):
    SVHN(root, split=split, download=True)

# Phase 5. torchvision's only GTSRB source (sid.erda.dk) is sometimes unreachable; then the Zenodo
# mirror below is used.
FashionMNIST(root, train=True, download=True)
FashionMNIST(root, train=False, download=True)
try:
    for split in ("train", "test"):
        GTSRB(root, split=split, download=True)
except Exception as e:
    print(f"GTSRB: torchvision's source failed ({e}); trying the Zenodo mirror.")
EOF
if [ ! -d "$SPTD_DATASETS/gtsrb/GTSRB/Final_Test/Images" ]; then
    "$SPTD_ENV/bin/python" "$SPTD_SLURM_DIR/gtsrb_from_zenodo.py" "$SPTD_DATASETS" ||
        printf '\nGTSRB download FAILED from both sources.\nThe other datasets are ready; see "Extra datasets" in experiments/slurm/README.md.\n\n'
fi

du -sh "$SPTD_ENV" "$SPTD_DATASETS"
echo "Setup done. Next: experiments/slurm/submit.sh timing"
