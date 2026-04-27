from html import parser
import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.my_ldm.Unet import DiffusionModelUnet
from Model.VAE.autoencoder_kl import AutoencoderKL
from Dataset.ldm_dataset import LdmModule
import lightning.pytorch as pl
from Model.my_ldm.diffusion import LatentDiffusion
from omegaconf import OmegaConf
import argparse
import torch

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", type=str, default="test")
    args = parser.parse_args()
    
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
            out_channels=model_cfg["out_channels"], )
    vae.load_state_dict(torch.load("/N/slate/tnn3/hoa/server_backup/Script/VAE/vae.pt", map_location ='cpu'))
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
        )
    ldm =LatentDiffusion(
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
        parameterization="eps",
        in_lens=6,
        out_lens=6,
        phase="test",
        name = args.name,
        project_name = "my_ldm"
    )
    trainer = pl.Trainer(**ldm.set_trainer_kwargs())
    dm = LdmModule(train_path="/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                  test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                  val_path="/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                  seq_len=12,
                  bs = 4)
    
    
    # trainer.fit(ldm, datamodule=dm)  
    trainer.test(ldm, datamodule=dm, ckpt_path = "/N/slate/tnn3/hoa/server_backup/OUT/my_ldm/6in6out_2gpu/checkpoints/009.ckpt")

if __name__ == "__main__":
    main()