import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pytorch_lightning import Trainer, seed_everything, loggers as pl_loggers
from pytorch_lightning.callbacks import (
    Callback, LearningRateMonitor, DeviceStatsMonitor,
    EarlyStopping, ModelCheckpoint, )
from pytorch_lightning.strategies import DDPStrategy
seed_everything(42)
import pytorch_lightning as pl
import os
import sys
import torchmetrics

sys.path.append("/N/slate/tnn3/temp/Rain")
import matplotlib.pyplot as plt
from nowcasting.hko.dataloader import get_dataloader
from nowcasting.net_params import convlstm_encoder_params, convlstm_forecaster_params
from config import cfg
from nowcasting.models.forecaster import Forecaster
from nowcasting.models.encoder import Encoder
from nowcasting.models.model import EF

import wandb
os.environ["WANDB_API_KEY"] = 'b04c84db6730b823abce504356d72ea4c72c8b67'
wandb.login()
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ensemble_dataset import *

from Model.ensemble.learn_coef import *
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def rename_key(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[6:]  
        new_state_dict[name] = v
    return new_state_dict
    


class LDMConvLSTM(pl.LightningModule):
    def __init__(self,lr = 3e-4, 
                 ensemble_type = "attention", 
                 project="Ensemble", 
                 name = "test", 
                 save_dirs = "",
                 phase = "train",
                 bce_loss_weight = 0,
                 regress_loss_weight = 1.,
                 ):
        super().__init__()
        self.lr= lr
        self.ensemble_type = ensemble_type
        self.project = project
        
        self.regress_loss = nn.MSELoss()
        self.bce_loss = nn.BCELoss()
        self.train_mse = torchmetrics.MeanSquaredError().to(device)
        self.val_mse = torchmetrics.MeanSquaredError().to(device)
        self.test_mse = torchmetrics.MeanSquaredError().to(device)
        
        self.train_mae = torchmetrics.MeanAbsoluteError().to(device)
        self.val_mae = torchmetrics.MeanAbsoluteError().to(device)
        self.test_mae = torchmetrics.MeanAbsoluteError().to(device)
        
        self.train_precision = torchmetrics.Precision(task="binary", average="none").to(device)
        self.val_precision = torchmetrics.Precision(task="binary", average="none").to(device)
        self.test_precision = torchmetrics.Precision(task="binary", average="none").to(device)

        self.train_recall = torchmetrics.Recall(task="binary", average="none").to(device)
        self.val_recall = torchmetrics.Recall(task="binary", average="none").to(device)
        self.test_recall = torchmetrics.Recall(task="binary", average="none").to(device)

        self.train_f1 = torchmetrics.F1Score(task="binary", average="none").to(device)
        self.val_f1 = torchmetrics.F1Score(task="binary", average="none").to(device)
        self.test_f1 = torchmetrics.F1Score(task="binary", average="none").to(device)
        self.name = f"train_{ensemble_type}_lr{lr}" if phase == "train" else f"test_{ensemble_type}_lr{lr}"
        self.phase = phase
        self.save_dirs = save_dirs
        self.save_example = os.path.join(self.save_dirs, "example")
        os.makedirs(self.save_example, exist_ok=True)
        self.get_conv_module()
        self.get_main_module()
        self.conv_module.eval()
        for param in self.conv_module.parameters():
            param.requires_grad = False
        self.save_hyperparameters()

    def visual(self,in_ldm, in_conv, target_, out_, out_path_ = "test.png"):
        nrows, ncols = 2, 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*3.6, nrows*3.6))
        cmap = plt.cm.jet
        cmap.set_bad(color='white')
        
        for row in range(nrows):
            for col in range(ncols):
                ax = axes[row, col]
                # ax.axis('off')
                if row == 0 and col == 0:
                    img = in_ldm
                    ax.set_xlabel("LDM Input", fontsize=12, rotation=0, weight='bold')
                elif row == 0 and  col == 1:
                    img = in_conv
                    ax.set_xlabel("Conv Input", fontsize=12, rotation=0, weight='bold')
                elif row == 1 and col == 0:
                    img = out_
                    ax.set_xlabel("Predict", fontsize=12, rotation=0, weight='bold')
                else:
                    img = target_
                    ax.set_xlabel("Target", fontsize=12, rotation=0, weight='bold')
                img = np.ma.masked_where(img <= 0.2, img)
                ax.imshow(img, cmap=cmap)

        plt.tight_layout()
        plt.show()
        if self.phase == "train":
            out_path = os.path.join(self.save_dirs,"img_train")
        else:
            out_path = os.path.join(self.save_dirs,"img_test")
        os.makedirs(out_path,exist_ok=True)
        plt.savefig(os.path.join(out_path,out_path_))
        plt.close()
    
    
    def get_main_module(self):
        if self.ensemble_type == "attention":
            self.torch_nn_module = AttentionFusion(channels=1).to(device)
        elif self.ensemble_type == "cnn_fusion":
            self.torch_nn_module = FusionCNN(in_channels=2, out_channels=1).to(device)
        elif self.ensemble_type == "unet":
            self.torch_nn_module = UNet(n_channels=2, n_classes=1).to(device)
        else:
            raise NotImplementedError("Module type not implemented")
    def get_conv_module(self):
        encoder = Encoder(convlstm_encoder_params[0],convlstm_encoder_params[1]).to(cfg.GLOBAL.DEVICE)
        forecaster = Forecaster(convlstm_forecaster_params[0], convlstm_forecaster_params[1]).to(cfg.GLOBAL.DEVICE)
        self.conv_module = EF(encoder = encoder, forecaster = forecaster).to(cfg.GLOBAL.DEVICE)
        state_dict = torch.load("/N/slate/tnn3/temp/Rain/output/regress/250919025512/checkpoints/checkpoint_best.pth", 
                                 map_location=cfg.GLOBAL.DEVICE)
        # print(state_dict)
        # breakpoint()
        self.conv_module.load_state_dict(state_dict["model_state_dict"])
    def get_input(self, batch):
        
        x_ldm, x_conv, y = batch
        x_conv = x_conv.permute(1,0,4,2,3)  # t,b,c,h,w
        x_conv = self.conv_module(x_conv)[0,...].squeeze()
        # print(x_conv.shape)
        # breakpoint()
        x_conv = x_conv.unsqueeze(1)  # b,c,h,w
        x_ldm = x_ldm.unsqueeze(1)  # b,c,h,w
        return x_ldm.to(device), x_conv.to(device), y.to(device)

    def forward(self, x_ldm, x_conv):
        if self.ensemble_type in ["attention", "cnn_fusion"]:
            y_pred = self.torch_nn_module(x_conv, x_ldm)
            return y_pred
        elif self.ensemble_type == "unet":
            input_ = torch.cat([x_conv, x_ldm], dim=1)
            y_pred = self.torch_nn_module(input_)
            return y_pred

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
    
    
    def training_step(self, batch, batch_idx):
        x_ldm, x_conv, y = self.get_input(batch)
        y_pred = self(x_ldm, x_conv)
        y = y.squeeze()
        y_pred = y_pred.squeeze()
        loss = self.regress_loss(y_pred, y)
        logit = (y>=0.2).float()
        
        self.train_mse(y_pred[logit==1], y[logit==1])
        self.train_mae(y_pred[logit==1], y[logit==1])
        self.train_precision((y_pred>=0.2).float(), (y>=0.2).float())
        self.train_recall((y_pred>=0.2).float(), (y>=0.2).float())
        self.train_f1((y_pred>=0.2).float(), (y>=0.2).float())
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        if self.global_step % 100 == 0:
            self.visual(in_ldm=x_ldm[0,0,...].detach().cpu().numpy(), 
                        in_conv=x_conv[0,0,...].detach().cpu().numpy(), 
                        target_=y[0,...].detach().cpu().numpy(), 
                        out_=y_pred[0,...].detach().cpu().numpy(), 
                        out_path_=f"train_epoch_{self.current_epoch}_step_{self.global_step}.png")
        return loss
    def on_train_epoch_end(self):
        train_mse = self.train_mse.compute()
        train_mae = self.train_mae.compute()
        train_precision = self.train_precision.compute()
        train_recall = self.train_recall.compute()
        train_f1 = self.train_f1.compute()
        print(f'Train MSE: {train_mse}, MAE: {train_mae}, Precision: {train_precision}, Recall: {train_recall}, F1: {train_f1}')
        self.log('train_MSE', train_mse)
        self.log('train_MAE', train_mae)
        self.log('train_Precision', train_precision)
        self.log('train_Recall', train_recall)
        self.log('train_F1', train_f1)
        self.train_mse.reset()
        self.train_mae.reset()
        self.train_precision.reset()
        self.train_recall.reset()
        self.train_f1.reset()
        
    def on_predict_epoch_start(self):
        os.makedirs(os.path.join(self.save_dirs,"npy"), exist_ok=True)
    
    def predict_step(self, batch, batch_idx):
        x_ldm, x_conv, y = self.get_input(batch)
        y_pred = self(x_ldm, x_conv)
        y = y.squeeze()
        y_pred = y_pred.squeeze()
        # self.log("test_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        
        for i in range(x_ldm.shape[0]):
            self.visual(in_ldm=x_ldm[i,0,...].detach().cpu().numpy(), 
                        in_conv=x_conv[i,0,...].detach().cpu().numpy(), 
                        target_=y[i,...].detach().cpu().numpy(), 
                        out_=y_pred[i,...].detach().cpu().numpy(), 
                        out_path_=f"epoch_{self.current_epoch}_batch_{batch_idx}_sample_{i}.png")
            
            save_data = np.concatenate([x_ldm[i,0,...].detach().cpu().numpy()[np.newaxis,...], 
                                        x_conv[i,0,...].detach().cpu().numpy()[np.newaxis,...], 
                                        y[i,...].detach().cpu().numpy()[np.newaxis,...], 
                                        y_pred[i,...].detach().cpu().numpy()[np.newaxis,...]], axis=0)
            
            np.save(os.path.join(self.save_dirs,f"npy/batch_{batch_idx}_{i}.npy"), save_data)
        

    
    # def on_predict_epoch_end(self):
    #     from datetime import datetime
    #     now = datetime.now()
    #     current_time = now.strftime("%H:%M:%S")
    #     test_mse = self.test_mse.compute()
    #     test_mae = self.test_mae.compute()
    #     test_precision = self.test_precision.compute()
    #     test_recall = self.test_recall.compute()
    #     test_f1 = self.test_f1.compute()
    #     print(f'Test Time: {current_time} -- Test MSE: {test_mse}, MAE: {test_mae}, Precision: {test_precision}, Recall: {test_recall}, F1: {test_f1}')
    #     self.log('test_MSE', test_mse)
    #     self.log('test_MAE', test_mae)
    #     self.log('test_Precision', test_precision)
    #     self.log('test_Recall', test_recall)
    #     self.log('test_F1', test_f1)
    #     self.test_mse.reset()
    #     self.test_mae.reset()
    #     self.test_precision.reset()
    #     self.test_recall.reset()
    #     self.test_f1.reset()

    def set_trainer_kwargs(self, **kwargs):
        last_ckpt = ModelCheckpoint(
        dirpath=os.path.join(self.save_dirs, "checkpoints"),
        filename='last',
        save_top_k=1,  
        save_last=True,
        every_n_epochs=1
        )
        # checkpoint_callback = ModelCheckpoint(
        #     monitor="val_F1",
        #     dirpath=os.path.join(self.save_dirs, "checkpoints"),
        #     filename="{epoch:03d}",
        #     auto_insert_metric_name=False,
        #     save_last=True,
        #     mode="max",
        # )
        callbacks = [last_ckpt]
        name = self.name
        wandb_logger = pl_loggers.WandbLogger(project=self.project,
                                                name=name,
                                                save_dir=self.save_dirs)
        log_every_n_steps = 20
        ret = dict(
            callbacks=callbacks,
            # log
            logger=[wandb_logger] if self.phase == "train" else False,
            log_every_n_steps=log_every_n_steps,
            # save
            default_root_dir=self.save_dirs,
            # ddp
            accelerator="cuda",
            strategy=DDPStrategy(find_unused_parameters=True),
            # optimization
            max_epochs=100,
            check_val_every_n_epoch=1,
            # NVIDIA amp
            precision=32,
            # misc
            num_sanity_val_steps=2,
            inference_mode=False,
            devices=[0]
        )
        
        return ret

