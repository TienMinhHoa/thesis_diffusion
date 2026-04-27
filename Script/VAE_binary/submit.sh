#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J vae8n
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem-per-gpu=50G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/VAE
echo /N/slate/tnn3/hoa/server_backup/Script/VAE
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python /N/slate/tnn3/hoa/server_backup/Script/VAE/train_2.py --cfg /N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/retrain_240/norm_8c/cfg.yaml --save /N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/retrain_240/norm_8c