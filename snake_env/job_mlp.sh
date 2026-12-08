#!/usr/bin/env bash
#SBATCH -A cs551
#SBATCH -p academic
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -C A30
#SBATCH -t 24:00:00
#SBATCH --mem=16G
#SBATCH --job-name=MLP_Walls
#SBATCH --output=MLP_%j.out
#SBATCH --error=MLP_%j.err

source ~/miniconda3/etc/profile.d/conda.sh
conda activate myenv

cd ~/scratch/Project4/Snake_RL/snake_env

export SDL_VIDEODRIVER=dummy
export SDL_AUDIODRIVER=dummy
export MPLBACKEND=Agg

python -u finetune_mlp_dynamic_walls.py \
    --episodes "$1" \
    --seed 595 \
    --model "mlp_dynamic_walls_${1}.pth"