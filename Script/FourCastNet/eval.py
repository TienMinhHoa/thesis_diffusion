import lightning.pytorch as pl
from lightning.pytorch.callbacks import (
    Callback, LearningRateMonitor, DeviceStatsMonitor,
    EarlyStopping, ModelCheckpoint, )
import matplotlib.pyplot as plt
import torch
from omegaconf import OmegaConf
from train import Deterministic
from lightning.pytorch import Trainer
import os
import sys 
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.FourCastNet.AFNO import PrecipiNetFinetung
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
oc_from_file = OmegaConf.load(open("/N/slate/tnn3/hoa/server_backup/Script/FourCastNet/cfg.yaml", "r"))
model = PrecipiNetFinetung(pretrain_path="/N/slate/tnn3/hoa/server_backup/model_weights/backbone.ckpt",
                            params = oc_from_file,
                            img_size=(480, 480), 
                            patch_size=(8,8),
                            radar_timesteps=6,
                            out_chans = 6).to(device)
net = Deterministic(model, project_name="FourCastNet", name="fintune_norm")
trainer = Trainer()
dm = net.get_dataloader(test = True)
trainer.test(model = net, datamodule = dm,
             ckpt_path="/N/slate/tnn3/hoa/server_backup/logs/FourCastNet/fintune_norm/checkpoints/004.ckpt")


