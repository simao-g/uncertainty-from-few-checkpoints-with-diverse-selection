#!/bin/bash
#SBATCH -p normal
#SBATCH --qos gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --job-name="cifar_teste"
#
# Submit from the sptd_code/ folder: the job runs in the directory where sbatch
# is called, and main.py, sptd_env/, datasets/ and results/ are found from there.
#   cd sptd_code && sbatch ../experiments/slurm/treino2.sh

source sptd_env/bin/activate
WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
