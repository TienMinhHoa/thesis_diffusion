#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J 8s
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem=200G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/LDM_bin
echo /N/slate/tnn3/hoa/server_backup/Script/LDM_bin
module load conda
conda activate /N/slate/tnn3/hoa/diffusion
python train.py --cfg /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/binary/8c/cfg.yaml --save /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/binary/8c_v2