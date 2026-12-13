#!/bin/bash

#SBATCH -J hw8
#SBATCH -o hw8.%j.out
#SBATCH -t 02:00:00
#SBATCH --p titanrtx
#SBATCH --gres=gpu:1

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1

#SBATCH --error=hw8.%j.err

set -e

cd ~/CSED342-HW8-20220993

source ~/anaconda3/etc/profile.d/conda.sh
conda activate hw8

echo "===== GPU Information ====="
nvidia-smi

echo "===== Training ====="
python train.py --out runs/baseline --device auto

echo "===== Validation ====="
python evaluate.py --checkpoint runs/baseline/best.pt --split val

echo "===== Test ====="
python evaluate.py --checkpoint runs/baseline/best.pt --split test

echo "===== Sampling ====="
python sample.py --checkpoint runs/baseline/best.pt --prompt "Once upon a time"

conda deactivate
echo "===== All tasks completed ====="