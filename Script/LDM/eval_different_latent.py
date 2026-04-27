from train_different_latent import PreDiffSEVIRPLModule
from omegaconf import OmegaConf
import torch
from lightning.pytorch import Trainer
import os
import sys
import matplotlib.pyplot as plt
from lightning.pytorch import Trainer, seed_everything
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ldm_dataset import LdmModule
from argparse import ArgumentParser
arg_parser = ArgumentParser()
arg_parser.add_argument('--save_path', type=str, default="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/8_channel_x0")
arg_parser.add_argument('--ckpt_path', type=str, default="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/8_channel_x0/checkpoints/439.ckpt")
arg_parser.add_argument('--size', type=int, default=480)
args = arg_parser.parse_args()
device = "cuda"
save_path = args.save_path
ckpt_path = args.ckpt_path
size = args.size
predict_save = os.path.join(save_path,f"predict_test_{ckpt_path.split('/')[-1].split('.')[0]}")
os.makedirs(predict_save,exist_ok=True)

dm = LdmModule(
                test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_len=12,
                bs = 6,
                preload = False,
                size = size
                )
dataloader = dm.test_dataloader()
pl_module = PreDiffSEVIRPLModule(
    total_num_steps=1000,
    save_dir=save_path,
    oc_file=os.path.join(save_path,"cfg.yaml"),
    test_phase=True,
    predict_save = predict_save,
    )
trainer_kwargs = pl_module.set_trainer_kwargs(
    devices=[0,1,2,3],
    num_nodes=1,
)
trainer = Trainer(**trainer_kwargs)
trainer.predict(model=pl_module,
            ckpt_path=ckpt_path,
                dataloaders=dataloader,
                weights_only=False)