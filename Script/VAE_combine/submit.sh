#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J v64ln
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem-per-gpu=50G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/VAE_combine
echo /N/slate/tnn3/hoa/server_backup/Script/VAE_combine
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python /N/slate/tnn3/hoa/server_backup/Script/VAE_combine/train_2.py --cfg /N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/64c_log_norm/cfg.yaml --save /N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/64c_log_norm