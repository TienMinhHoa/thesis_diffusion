#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J e16
#SBATCH -t 8:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem-per-gpu=50G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/LDM
echo /N/slate/tnn3/hoa/server_backup/Script/LDM
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python /N/slate/tnn3/hoa/server_backup/Script/LDM/eval.py --save_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Normal/16_channels --ckpt_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/Normal/16_channels/checkpoints/488.ckpt --size 240
