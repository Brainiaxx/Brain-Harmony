#!/bin/bash

#SBATCH --job-name=brainharmonix-finetune
#SBATCH --output=logs/finetune.%j.out
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --partition=acltr
#SBATCH --exclude=cn[3-6,8,12,14-17],desktop[1,3-9,12,15],asus1,asus2,dgx1
#SBATCH --mail-type=BEGIN,FAIL,END

echo "Running on $(hostname):"

echo "Activating Environment"
module load Anaconda3
source activate brainharmonix

# Run
echo "Run finetuning"
export PYTHONPATH="$PWD"
unset SLURM_PROCID
accelerate launch modules/harmonizer/stage2_finetune/main_finetune.py \
    --model vit_base_patch16 \
    --finetune checkpoints/harmonizer/model.pth \
    --dataset_name AbideI \
    --nb_classes 2 \
    --split_seed 0 \
    --batch_size 1 \
    --accum_iter 16 \
    --num_workers 4 \
    --epochs 50 \
    --lr 5e-4 --layer_decay 0.65 \
    --weight_decay 0.05 --drop_path 0.1 --encoders_freeze \
    --output_dir experiments/stage2_finetune/AbideI \
    --log_dir experiments/stage2_finetune/AbideI
