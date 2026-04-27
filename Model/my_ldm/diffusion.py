import torch
import torch.nn as nn
import numpy as np
from lightning.pytorch import Trainer, seed_everything, loggers as pl_loggers
import lightning.pytorch as pl
from contextlib import contextmanager
from functools import partial
import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.my_ldm.utils import make_beta_schedule, extract_into_tensor
from Model.my_ldm.ema import LitEma
from einops import rearrange
import sys
from Model.my_ldm.Unet import DiffusionModelUnet
from Model.VAE.autoencoder_kl import AutoencoderKL
from Model.VAE.distribution import DiagonalGaussianDistribution
from Dataset.ldm_dataset import LdmModule
from omegaconf import OmegaConf
from Model.my_ldm.plms import PLMDSampler
import matplotlib.pyplot as plt
import os
import torchmetrics
import wandb
from lightning.pytorch.callbacks import (
    Callback, LearningRateMonitor, DeviceStatsMonitor,
    EarlyStopping, ModelCheckpoint, )
from lightning.pytorch.strategies import DDPStrategy
os.environ["WANDB_API_KEY"] = 'b04c84db6730b823abce504356d72ea4c72c8b67'
wandb.login()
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
            ax.set_title(f"step {col+1 if row==0 else ''} ")
            # Gắn tiêu đề cho cột đầu của mỗi dòng
            if col == 0:
                ax.set_ylabel(titles[row], fontsize=12, rotation=0, labelpad=40, weight='bold')
    plt.tight_layout()
    plt.show()
    plt.savefig(out_path_)
    plt.close()
class LatentDiffusion(pl.LightningModule):
    def __init__(self,
        model,
        autoencoder,
        context_encoder=None,
        timesteps=1000,
        beta_schedule="linear",
        loss_type="l2",
        use_ema=True,
        lr=1e-4,
        lr_warmup=0,
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        parameterization="eps",
        in_lens = 6,
        out_lens = 6,
        latent_shape = (4,6,60,60),
        project_name = "my_ldm",
        name = "test",
        phase = "train"
    ):
        super().__init__()
        self.model = model
        self.autoencoder = autoencoder
        for param in autoencoder.parameters():
            param.requires_grad = False
        self.conditional = (context_encoder is not None)
        self.context_encoder = context_encoder
        self.lr = lr
        self.lr_warmup = lr_warmup
        self.out_seqs = out_lens
        self.in_seqs = in_lens
        self.register_buffer("scale_factor", torch.tensor(1.0))
        assert parameterization in ["eps", "x0"], 'currently only supporting "eps" and "x0"'
        self.parameterization = parameterization
        self.latent_shape = latent_shape
        self.use_ema = use_ema
        self.phase = phase
        if self.use_ema:
            self.model_ema = LitEma(self.model)

        self.register_schedule(
            beta_schedule=beta_schedule, timesteps=timesteps,
            linear_start=linear_start, linear_end=linear_end, 
            cosine_s=cosine_s
        )
        self.name = name
        self.project_name = project_name
        self.loss_type = loss_type
        self.save_dirs = f"/N/slate/tnn3/hoa/server_backup/OUT/{self.project_name}/{self.name}"
        os.makedirs(f"{self.save_dirs}/example", exist_ok=True)
        os.makedirs(f"{self.save_dirs}/img_out", exist_ok=True)
        os.makedirs(f"{self.save_dirs}/npy_out", exist_ok=True)
        self.lr = 1e-3
        self.context = []
        self.target = []
        self.predict = []
        self.test_mse = torchmetrics.MeanSquaredError()
        self.test_mae = torchmetrics.MeanAbsoluteError()
        self.count_test = 0
        self.save_hyperparameters()
    def register_schedule(self, beta_schedule="linear", timesteps=1000,
                          linear_start=1e-4, linear_end=2e-2, cosine_s=8e-3):

        betas = make_beta_schedule(
            beta_schedule, timesteps,
            linear_start=linear_start, linear_end=linear_end,
            cosine_s=cosine_s
        )
        alphas = 1. - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1., alphas_cumprod[:-1])

        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.linear_start = linear_start
        self.linear_end = linear_end
        assert alphas_cumprod.shape[0] == self.num_timesteps, 'alphas have to be defined for each timestep'

        to_torch = partial(torch.tensor, dtype=torch.float32)

        self.register_buffer('betas', to_torch(betas))
        self.register_buffer('alphas_cumprod', to_torch(alphas_cumprod))
        self.register_buffer('alphas_cumprod_prev', to_torch(alphas_cumprod_prev))

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer('sqrt_alphas_cumprod', to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', to_torch(np.sqrt(1. - alphas_cumprod)))

    @contextmanager
    def ema_scope(self, context=None):
        if self.use_ema:
            self.model_ema.store(self.model.parameters())
            self.model_ema.copy_to(self.model)
            if context is not None:
                print(f"{context}: Switched to EMA weights")
        try:
            yield None
        finally:
            if self.use_ema:
                self.model_ema.restore(self.model.parameters())
                if context is not None:
                    print(f"{context}: Restored training weights")

    def get_first_stage_encoding(self, encoder_posterior):
        if isinstance(encoder_posterior, DiagonalGaussianDistribution):
            z = encoder_posterior.sample()
        elif isinstance(encoder_posterior, torch.Tensor):
            z = encoder_posterior
        else:
            raise ValueError(f"Don't know how to handle {type(encoder_posterior)}")
        return z*self.scale_factor
    def encode_first_stage(self, x):
        batch, channel, depth, height, width = x.shape
        x = rearrange(x,'b c d h w -> (b d) c h w',
                      b = batch, d = depth, c = channel, h = height, w = width)
        encode = self.autoencoder.encode(x)
        encode = self.get_first_stage_encoding(encode).detach()
        encode = rearrange(encode,'(b d) c h w -> b c d h w',
                          b = batch, d = depth, 
                          c = encode.shape[1], 
                          h = encode.shape[2], 
                          w = encode.shape[3])
        return encode
    
    def decode_first_stage(self, z):
        z = 1./self.scale_factor * z
        z = rearrange(z,'b c d h w -> (b d) c h w',
                      b = z.shape[0], d = z.shape[2], 
                      c = z.shape[1], h = z.shape[3], 
                      w = z.shape[4])
        dec = self.autoencoder.decode(z)
        batch, channel, height, widht = dec.shape
        dec = rearrange(dec,'(b d) c h w -> b c d h w',
                        b = batch//self.out_seqs, c = channel, d = self.out_seqs, h = height, w = widht)
        return dec
    
    def apply_model(self, x_noisy, t, cond=None, return_ids=False):
        if self.conditional:
            cond = self.encode_first_stage(cond)
        with self.ema_scope():
            return self.model(x_noisy, t, context=cond)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
            extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
        )

    def get_loss(self, pred, target, mean=True):
        if self.loss_type == 'l1':
            loss = (target - pred).abs()
            if mean:
                loss = loss.mean()
        elif self.loss_type == 'l2':
            if mean:
                loss = torch.nn.functional.mse_loss(target, pred)
            else:
                loss = torch.nn.functional.mse_loss(target, pred, reduction='none')
        else:
            raise NotImplementedError("unknown loss type '{loss_type}'")

        return loss

    def p_losses(self, x_start, t, noise=None, context=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_out = self.model(x_noisy, t, context=context)

        if self.parameterization == "eps":
            target = noise
        elif self.parameterization == "x0":
            target = x_start
        else:
            raise NotImplementedError(f"Parameterization {self.parameterization} not yet supported")

        return self.get_loss(model_out, target, mean=False).mean()
    def get_input(self, batch):
        # print(batch.shape)
        # breakpoint()
        batch = batch.permute(0,4,1,2,3)
        # breakpoint()
        x = batch[:,:,:self.in_seqs,...]
        y = batch[:,:,self.in_seqs:,...]
        # print(x.shape, y.shape)
        # breakpoint()
        return x,y
    
    def forward(self, x, *args, **kwargs):
        t = torch.randint(0, self.num_timesteps, (x.shape[0],), device=self.device).long()
        return self.p_losses(x, t, *args, **kwargs)

    def shared_step(self, batch):
        (x,y) = self.get_input(batch)
        y = self.encode_first_stage(y)
        # print(y.shape)
        context = self.encode_first_stage(x) if self.conditional else None
        print(context,context.shape, y.shape)
        breakpoint()
        return self(y, context=context)

    def training_step(self, batch, batch_idx):
        (context,target) = self.get_input(batch)
        loss = self.shared_step(batch)
        self.log("train_loss", loss, on_step=True,prog_bar=True, sync_dist=True)
        self.log("train_loss_epoch", loss, prog_bar=False, on_epoch=True, on_step=False,sync_dist=True)
        if batch_idx == 0:
            sampler = PLMDSampler(model = self)
            out,_ = sampler.sample(
                        S = 30,
                         batch_size=context.shape[0],
                         shape = self.latent_shape,
                         conditioning=context
                        )
            out = self.decode_first_stage(out)
            for i in range(out.shape[0]):
                visual(context[i,...].squeeze().cpu().numpy(), 
                       target[i,...].squeeze().cpu().numpy(), 
                       out[i,...].squeeze().cpu().numpy(), 
                       out_path_ = f"{self.save_dirs}/example/train_epoch_{self.current_epoch}_{i}.png")
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        (context,target) = self.get_input(batch)
        loss = self.shared_step(batch)
        with self.ema_scope():
            loss_ema = self.shared_step(batch)
        log_params = {"on_step": False, "on_epoch": True, "prog_bar": True, "sync_dist":True}
        self.log("val_loss", loss, **log_params)
        self.log("val_loss_ema", loss_ema, **log_params)
        if batch_idx == 0:
            sampler = PLMDSampler(model = self)
            out,_ = sampler.sample(
                        S = 30,
                         batch_size=context.shape[0],
                         shape = self.latent_shape,
                         conditioning=context
                        )
            out = self.decode_first_stage(out)
            for i in range(out.shape[0]):
                visual(context[i,...].squeeze().cpu().numpy(), 
                       target[i,...].squeeze().cpu().numpy(), 
                       out[i,...].squeeze().cpu().numpy(), 
                       out_path_ = f"{self.save_dirs}/example/val_epoch_{self.current_epoch}_{self.local_rank}_{i}.png")
    def on_train_batch_end(self, *args, **kwargs):
        if self.use_ema:
            self.model_ema(self.model)
            
    def test_step(self, batch, batch_idx):
        (context,target) = self.get_input(batch)
        sampler = PLMDSampler(model = self)
        out,_ = sampler.sample(
                        S = 500,
                        batch_size=context.shape[0],
                        shape = self.latent_shape,
                        conditioning=context
                    )
        out = self.decode_first_stage(out)
        for i in range(out.shape[0]):
            visual(context[i,...].squeeze().cpu().numpy(), 
                    target[i,...].squeeze().cpu().numpy(), 
                    out[i,...].squeeze().cpu().numpy(), 
                    out_path_ = f"{self.save_dirs}/img_out/test_{self.count_test}_{self.local_rank}.png")
            np.save(f"{self.save_dirs}/npy_out/{self.count_test}_{self.local_rank}.npy", out[i,...].squeeze().cpu().numpy())
            self.count_test += 1
            self.context.append(context[i,...].squeeze().cpu().numpy())
            self.target.append(target[i,...].squeeze().cpu().numpy())
            self.predict.append(out[i,...].squeeze().cpu().numpy())
            self.test_mse(out[i,...].squeeze().cpu(), target[i,...].squeeze().cpu())
            self.test_mae(out[i,...].squeeze().cpu(), target[i,...].squeeze().cpu())
    def on_test_epoch_end(self):
        mse = self.test_mse.compute()
        mae = self.test_mae.compute()
        print(f"Test MSE: {mse}, Test MAE: {mae}")
    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr,
            betas=(0.9, 0.99), eps=1e-8, weight_decay=1e-2)
        return optimizer
    # def optimizer_step(
    #     self,
    #     epoch,
    #     batch_idx,
    #     optimizer,
    #     optimizer_closure,
    #     **kwargs
    # ):
    #     if self.trainer.global_step < self.lr_warmup:
    #         lr_scale = (self.trainer.global_step + 1) / self.lr_warmup
    #         for pg in optimizer.param_groups:
    #             pg['lr'] = lr_scale * self.lr

    #     super().optimizer_step(
    #         epoch, batch_idx, optimizer,
    #         optimizer_closure,
    #         **kwargs
    #     )
    def set_trainer_kwargs(self, **kwargs):
        last_ckpt = ModelCheckpoint(
        dirpath=os.path.join(self.save_dirs, "checkpoints"),
        filename='last',
        save_top_k=1,  
        save_last=True,
        every_n_epochs=1
        )
        checkpoint_callback = ModelCheckpoint(
            monitor="val_loss",
            dirpath=os.path.join(self.save_dirs, "checkpoints"),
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
                                                name = self.name,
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
            max_epochs=200,
            check_val_every_n_epoch=5,
            # NVIDIA amp
            precision=32,
            # misc
            num_sanity_val_steps=2,
            inference_mode=False,
            # devices = [0]
        )
        
        return ret

if __name__ == "__main__":
    device = "cuda"
    cfg = OmegaConf.load('/N/slate/tnn3/hoa/server_backup/Script/VAE/cfg.yaml')
    model_cfg = cfg.model
    vae = AutoencoderKL(
            down_block_types=model_cfg["down_block_types"],
            in_channels=model_cfg["in_channels"],
            block_out_channels=model_cfg["block_out_channels"],
            act_fn=model_cfg["act_fn"],
            latent_channels=model_cfg["latent_channels"],
            up_block_types=model_cfg["up_block_types"],
            norm_num_groups=model_cfg["norm_num_groups"],
            layers_per_block=model_cfg["layers_per_block"],
            out_channels=model_cfg["out_channels"], ).to(device)
    vae.load_state_dict(torch.load("/N/slate/tnn3/hoa/server_backup/Script/VAE/vae.pt"))
    unet = DiffusionModelUnet(
            with_conditioning=True,
            cross_attention_dim=16,
            img_size = (60,60),
            spatial_dims=3,
            in_channels=16,
            out_channels=1,
            num_res_blocks=2,
            num_channels=(64, 256, 256, 256),
            attention_levels=(True, True, True, True),
            num_head_channels=(8, 8, 8, 8),
        ).to(device)
    a =LatentDiffusion(
        model = unet,
        autoencoder=vae,
        timesteps=1000,
        context_encoder=vae,
        beta_schedule="linear",
        loss_type="l2",
        use_ema=True,
        lr=1e-4,
        lr_warmup=0,
        linear_start=1e-4,
        linear_end=2e-2,
        cosine_s=8e-3,
        in_lens=6,
        out_lens=6,
        phase="train",
        parameterization="eps",
    ).to(device)
    dm = LdmModule(seq_len=12, bs = 2)
    trainer = pl.Trainer(accelerator="gpu", devices=1, max_epochs=1)
    trainer.fit(a, datamodule=dm)  
    trainer.test(a, datamodule=dm)