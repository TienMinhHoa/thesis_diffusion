from train_image_pool_mse import PreDiffSEVIRPLModule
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
                img = target_[col,...]
            else:
                img = out_[col,...]
            ax.imshow(img)

            # Gắn tiêu đề cho cột đầu của mỗi dòng
            if col == 0:
                ax.set_ylabel(titles[row], fontsize=12, rotation=0, labelpad=40, weight='bold')

    plt.tight_layout()
    plt.show()
    out_path = os.path.join(save_path,"img_out")
    os.makedirs(out_path,exist_ok=True)
    plt.savefig(os.path.join(out_path,out_path_))
    plt.close()
dm = LdmModule(
                test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_len=12,
                bs = 4,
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