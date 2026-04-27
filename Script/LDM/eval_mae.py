from train_mae import PreDiffSEVIRPLModule
from omegaconf import OmegaConf
import torch
from lightning.pytorch import Trainer
import os
import sys
import matplotlib.pyplot as plt
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ldm_dataset import LdmModule
import matplotlib.pyplot as plt
device = "cuda"
save_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/loss_combine/mae_norm"
oc_from_file = OmegaConf.load(open(os.path.join(save_path,"cfg.yaml"), "r"))
latent_model_cfg = oc_from_file["model"]["latent_model"]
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

pl_module = PreDiffSEVIRPLModule(
        total_num_steps=1000,
        save_dir=save_path,
        oc_file=os.path.join(save_path,"cfg.yaml"),
        test_phase=True,
        predict_save = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/loss_combine/mae_norm/predict_test"
        )
trainer_kwargs = pl_module.set_trainer_kwargs(
    devices=[0,1,2,3],
    num_nodes=1,
)
trainer = Trainer(**trainer_kwargs)
# state_dict = torch.load("/home/student/hoa/server_backup/temp/LDM.pt", map_location=device)
# pl_module.torch_nn_module.to(device)
# pl_module.torch_nn_module.load_state_dict(state_dict)
# pl_module.first_stage_model.to(device)


dm = LdmModule(
                test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_len=12,
                bs = 2,
                preload = False
                )
dataloader = dm.test_dataloader()
trainer.predict(model=pl_module,
             ckpt_path="/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/loss_combine/mae_norm/checkpoints/259.ckpt",
                dataloaders=dataloader)