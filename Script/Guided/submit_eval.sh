#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J guided
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem-per-gpu=50G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/Guided
echo /N/slate/tnn3/hoa/server_backup/Script/Guided
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python eval.py --save_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Normal/8_channels --ckpt_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Normal/8_channels/checkpoints/488.ckpt  --size 240 --predict_save /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Guided/Normal/8c