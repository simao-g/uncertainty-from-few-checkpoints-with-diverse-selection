#!/bin/bash
#SBATCH -p normal
#SBATCH --qos gpu_batch
#SBATCH --gres=gpu:1
#SBATCH --job-name="cifar_teste"

source sptd_env/bin/activate
WANDB_MODE=offline python main.py --sc-method nntd --epochs 100 --dataset cifar10 --gpu-id 0 --seed 42 --lr 0.01 --weight-decay 0.0001
