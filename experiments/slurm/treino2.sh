#!/bin/bash
#SBATCH -p normal
#SBATCH --qos gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --job-name="cifar_teste"
#
# The job of the original seed-42 run (before tasks 2.1-2.3). For the new runs, use submit.sh
# and train.sh instead (README.md in this folder).
#
# Submit from the sptd_code/ folder: the job runs in the directory where sbatch
# is called, and main.py, sptd_env/, datasets/ and results/ are found from there.
#   cd sptd_code && sbatch ../experiments/slurm/treino2.sh

source sptd_env/bin/activate
WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
