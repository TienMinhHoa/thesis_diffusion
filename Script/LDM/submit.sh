#!/bin/bash -l
#SBATCH -A r00043
#SBATCH -J 8c_image_latent_learn
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -p gpu 
#SBATCH --gpus 4
#SBATCH --mem=200G
#SBATCH --cpus-per-gpu=8
cd /N/slate/tnn3/hoa/server_backup/Script/LDM
echo /N/slate/tnn3/hoa/server_backup/Script/LDM
module load conda
conda activate /N/scratch/tnn3/TMHOA/diffusion/
python /N/slate/tnn3/hoa/server_backup/Script/LDM/train_different_image.py --cfg /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/different_image/8c_image_loss_learn/cfg.yaml --save /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/different_image/8c_image_loss_learn
# python eval_different_image.py --save_path N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/different_image/8c --ckpt_path /N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/different_image/test/checkpoints/150.ckpt