#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J e16
#SBATCH -t 8:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem-per-gpu=50G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/LDM_bin
echo /N/slate/tnn3/hoa/server_backup/Script/LDM_bin
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python /N/slate/tnn3/hoa/server_backup/Script/LDM_bin/eval.py --save_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/sparse/8c --ckpt_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/sparse/8c/checkpoints/499.ckpt --size 240