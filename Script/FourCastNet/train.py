from gc import callbacks
import warnings
from typing import Sequence, Union, Dict
from collections import OrderedDict
from omegaconf import OmegaConf
import numpy as np
import torch
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR
from lightning.pytorch import Trainer, seed_everything, loggers as pl_loggers
from lightning.pytorch.strategies import DDPStrategy
import lightning.pytorch as pl
import torchmetrics
from lightning.pytorch.callbacks import (
    Callback, LearningRateMonitor, DeviceStatsMonitor,
    EarlyStopping, ModelCheckpoint, )
import matplotlib.pyplot as plt
import os
import sys
import wandb
os.environ["WANDB_API_KEY"] = 'b04c84db6730b823abce504356d72ea4c72c8b67'
wandb.login()
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.fourcastNet_dataset import FourCastNetModule

from Model.FourCastNet.AFNO import PrecipiNetFinetung
def visual(in_,target_,out_, out_path_ = "test.png"):
    titles = ["Input", "Target", "Prediction"]
    nrows, ncols = 3, 6
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*1.8, nrows*1.8))
    for row in range(nrows):
        for col in range(ncols):
            ax = axes[row, col]
            ax.axis('off')
            if row == 0:
                img = in_[col,...]
            elif row == 1:
                if col >= target_.shape[0]:
                    img = np.full_like(in_[col,...],0)
                else:
                    img = target_[col,...]
            else:
                if col >= out_.shape[0]:
                    img = np.full_like(in_[col,...],0)
                    print("filling zero")
                else:
                    img = out_[col,...]
            cmap = plt.cm.jet
            cmap.set_bad(color='white')
            x = np.ma.masked_where(img <= 0.2, img)
            ax.imshow(x, cmap = cmap)
            ax.set_frame_on(True)
            ax.set_title("test")
            # Gắn tiêu đề cho cột đầu của mỗi dòng
            if col == 0:
                ax.set_ylabel(titles[row], fontsize=12, rotation=0, labelpad=40, weight='bold')

    plt.tight_layout()
    plt.show()
    plt.savefig(out_path_)
    plt.close()
class Deterministic(pl.LightningModule):
    def __init__(self, 
                 torch_nn_module,
                 project_name = "Deterministic",
                 name = "test",
                 in_len = 6,
                 out_len = 6,
                 era_len = 20,
                 phase = "train"
                 ):
        super(Deterministic,self).__init__()
        self.torch_nn_module = torch_nn_module
        self.save_dir = os.path.join("/N/slate/tnn3/hoa/server_backup/logs", project_name, name)
        self.project_name = project_name
        self.name = name
        self.in_len = in_len
        self.out_len = out_len
        self.era_len = era_len
        self.phase = phase
        self.test_mse = torchmetrics.MeanSquaredError()
        self.test_mae = torchmetrics.MeanAbsoluteError()
        # self.save_hyperparameters()

    def forward(self,x):
        return self.torch_nn_module(x)
    def get_input(self,x):
        input_radar_ = x[:,:self.in_len,:,:]
        input_era_ = x[:,self.in_len+self.out_len:,:,:]
        target_ = x[:,self.in_len:self.in_len+self.out_len,:,:]
        return input_radar_, input_era_, target_
    def training_step(self, batch, batch_idx):
        x_radar, x_era, y = self.get_input(batch)
        try:
            x = torch.cat([x_era, x_radar], dim=1)
        except:
            print(x_radar.shape, x_era.shape)
            breakpoint()
        y_hat = self(x)
        logit_truth = torch.where(y>=0.2,1,0)
        mse_loss = torch.nn.functional.mse_loss(y_hat[logit_truth == 1], y[logit_truth == 1])
        mae_loss = torch.nn.functional.l1_loss(y_hat[logit_truth == 1], y[logit_truth == 1])
        loss = 0.5*(mse_loss + mae_loss)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_loss_epoch", loss, prog_bar=False, on_epoch=True, on_step=False,sync_dist=True)
        return loss
    

    def validation_step(self, batch, batch_idx):
        x_radar, x_era, y = self.get_input(batch)
        try:
            x = torch.cat([x_era, x_radar], dim=1)
        except:
            print(x_radar.shape, x_era.shape)
            breakpoint()
        # breakpoint()
        y_hat = self(x)
        logit_truth = torch.where(y>=0.2,1,0)
        mse_loss = torch.nn.functional.mse_loss(y_hat[logit_truth == 1], y[logit_truth == 1])
        mae_loss = torch.nn.functional.l1_loss(y_hat[logit_truth == 1], y[logit_truth == 1])
        loss = 0.5*(mse_loss + mae_loss)
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_loss_epoch", loss, prog_bar=False, on_epoch=True, on_step=False,sync_dist=True)
        return loss
    
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.torch_nn_module.parameters(), lr=1e-4, weight_decay=1e-2)
        return optimizer
    
    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_radar, x_era,y = self.get_input(batch)
        x = torch.cat([x_era, x_radar], dim=1)
        return self(x)
    
    def test_step(self, batch, batch_idx):
        x_radar, x_era, y = self.get_input(batch)
        x = torch.cat([x_era, x_radar], dim=1)
        y_hat = self(x).squeeze().detach().cpu()
        y = y.squeeze().detach().cpu()
        x_radar = x_radar.squeeze().detach().cpu()
        logit_truth = np.where(y>=0.2,1,0)
        # print(y_hat[logit_truth == 1])
        # print(y[logit_truth == 1])
        # breakpoint()
        self.test_mse(y_hat[logit_truth == 1], y[logit_truth == 1])
        self.test_mae(y_hat[logit_truth == 1], y[logit_truth == 1])
        for i in range(y_hat.shape[0]):
            visual(x_radar[i,...], y[i,...], y_hat[i,...], out_path_ = f"{self.save_dir}/img_out/{batch_idx*y_hat.shape[0]+i}.png")
    def on_test_epoch_end(self):
        test_mse = self.test_mse.compute()
        test_mae = self.test_mae.compute()  
        print(f"Test MSE: {test_mse}, Test MAE: {test_mae}")
        self.test_mse.reset()
        self.test_mae.reset()       
    
    
    def get_dataloader(self, test = True):
        if not test:
            dm = FourCastNetModule(train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/train.json", 
                    val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/val.json", 
                    test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                    bs = 12,
                    seq_len = self.in_len + self.out_len,
                    train_phase = True)
        else:
            dm = FourCastNetModule(train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                    val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                    test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                    # test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                    bs = 4,
                    seq_len = self.in_len + self.out_len,
                    train_phase = True)
        return dm
    def set_trainer_kwargs(self, **kwargs):
        last_ckpt = ModelCheckpoint(
        dirpath=os.path.join(self.save_dir, "checkpoints"),
        filename='last',
        save_top_k=1,  
        save_last=True,
        every_n_epochs=1
        )
        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            dirpath=os.path.join(self.save_dir, "checkpoints"),
            filename="{epoch:03d}",
            auto_insert_metric_name=False,
            save_last=True,
            mode="min",
        )
        callbacks = [last_ckpt,checkpoint_callback]
        callbacks += EarlyStopping(monitor="val_loss",
                                        min_delta=0.0,
                                        patience=5,
                                        verbose=False,
                                        mode="min"), 
        wandb_logger = pl_loggers.WandbLogger(project=self.project_name,
                                                name = self.save_dir.split("/")[-1],
                                                save_dir=self.save_dir)
        log_every_n_steps = 50
        ret = dict(
            callbacks=callbacks,
            # log
            logger=[wandb_logger] if self.phase == "train" else False,
            log_every_n_steps=log_every_n_steps,
            # save
            default_root_dir=self.save_dir,
            # ddp
            accelerator="cuda",
            strategy=DDPStrategy(find_unused_parameters=True),
            # optimization
            max_epochs=500,
            check_val_every_n_epoch=1,
            # NVIDIA amp
            precision=32,
            # misc
            num_sanity_val_steps=2,
            inference_mode=False,
            # devices = [0]
        )
        
        return ret
    
def main():
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oc_from_file = OmegaConf.load(open("/N/slate/tnn3/hoa/server_backup/Script/FourCastNet/cfg.yaml", "r"))
    model = PrecipiNetFinetung(pretrain_path="/N/slate/tnn3/hoa/server_backup/model_weights/backbone.ckpt",
                               params = oc_from_file,
                               img_size=(480, 480), 
                               patch_size=(8,8),
                               radar_timesteps=6,
                               out_chans = 6).to(device)
    net = Deterministic(model, project_name="FourCastNet", name="fintune_Unet")
    trainer = Trainer(**net.set_trainer_kwargs())
    dm = net.get_dataloader(test = False)
    trainer.fit(model = net, datamodule = dm)
if __name__ == "__main__":
    main()