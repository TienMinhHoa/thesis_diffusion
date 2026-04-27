#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J diff_v3
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem=200G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/LDM_image
echo /N/slate/tnn3/hoa/server_backup/Script/LDM_image
module load conda
conda activate diffusion
python /N/slate/tnn3/hoa/server_backup/Script/LDM_image/train_different.py --cfg /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_image/8c_diff_v3/cfg.yaml --save /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_image/8c_diff_v3