# Setup Guide 

This document outlines the steps to configure the virtual environment and resolve dependencies to run this codebase natively on Windows using Anaconda and PowerShell (or the VS Code integrated terminal).

## 1. Terminal Configuration (First-time setup only)
To ensure the `conda` command is recognized in PowerShell and to prevent Windows security execution blocks:

1. Open the **Anaconda Prompt** (via the Windows Start menu) and run:
   ```powershell
   conda init powershell

2. Open **Windows PowerShell** as Administrator, run the following command, and confirm with Y (or S depending on your OS language):
    ```powershell
    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

3. Close all terminal windows and restart VS Code.

## 2. Environment Creation & Activation
Navigate to the project folder and create a Conda environment with the recommended Python version to avoid conflicts:
    ```powershell
    conda create -n sptd_env python=3.10
    conda activate sptd_env
## 
## 3. Installing Dependencies & Fixing Errors
   Install the requirements.txt

Mandatory Fix (No module named 'pkg_resources' error):
The wandb library version used in this project conflicts with newer
versions of setuptools. You must downgrade setuptools for the code to
run:
    ```powershell
    pip install "setuptools<70.0.0"

## 4. Running the Code
Due to PowerShell's specific syntax on Windows, the environment variable to disable Weights & Biases cloud syncing (WANDB_MODE) must be declared differently than on Linux.

To run the training locally, open the terminal in the `sptd_code/` folder and use the following command:
    ```powershell
    $env:WANDB_MODE="offline"; python main.py --sc-method nntd --epochs 50 --dataset cifar10 --gpu-id 0 --seed 42


