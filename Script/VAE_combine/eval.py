# from train import VAESEVIRPLModule
import torch
import sys
import numpy as np
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Model.VAE_binary.autoencoder_kl import AutoencoderKL
from Dataset.autoencoder_dataset import PrecipitationModule
from Dataset.constant import MAX_VAE, SCALE
from omegaconf import OmegaConf
from Evaluation.image_eval import compute_mae, compute_mse, compute_tp_fp_tn_fn, compute_bias, compute_csi, compute_cc
import pandas as pd
import matplotlib.pyplot as plt
import json

device = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load config from the attached folder
oc_from_file = OmegaConf.load("/N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/16c_log_norm/cfg.yaml")

# Load checkpoint - update path as needed
checkpoint_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/16c_log_norm/checkpoints/epoch=402.ckpt"
state_dict = torch.load(checkpoint_path, map_location=device, weights_only=False)['state_dict']
new_state_dict = {}
for k, v in state_dict.items():
    if "loss" in k or "torch_nn_module." not in k:
        continue
    new_key = k.replace("torch_nn_module.", "")
    new_state_dict[new_key] = v
model_cfg = oc_from_file["model"]
model = AutoencoderKL(
            down_block_types=model_cfg["down_block_types"],
            in_channels=model_cfg["in_channels"],
            block_out_channels=model_cfg["block_out_channels"],
            act_fn=model_cfg["act_fn"],
            latent_channels=model_cfg["latent_channels"],
            up_block_types=model_cfg["up_block_types"],
            norm_num_groups=model_cfg["norm_num_groups"],
            layers_per_block=model_cfg["layers_per_block"],
            out_channels=model_cfg["out_channels"], ).to(device)

model.load_state_dict(new_state_dict)
model.eval()

# Setup data paths
dm = PrecipitationModule(
    # train_path="/N/slate/tnn3/hoa/Precipitation_nowcasting/Lib/utils/all_trainpath_nonan.json",
    # val_path="/N/slate/tnn3/hoa/Precipitation_nowcasting/Lib/utils/all_valpath_nonan.json",
    test_path="/N/slate/tnn3/hoa/server_backup/utils/Data/vae/test_vae.json",
    bs=2,
    train_phase=False,
    )

def visual(binary, regress, combined, target, out):
    """Visualize binary, regression, combined (binary*regression), and target"""
    vmin = min(combined.min(), target.min())
    vmax = max(combined.max(), target.max())
    cmap = plt.cm.jet
    
    fig, ax = plt.subplots(nrows=1, ncols=4, figsize=(16, 4))
    
    # Binary map
    im0 = ax[0].imshow(binary, cmap='gray', vmin=0, vmax=1)
    ax[0].set_title("Binary Map")
    ax[0].axis('off')
    fig.colorbar(im0, ax=ax[0], orientation='vertical', fraction=0.046, pad=0.04)

    # Regression map
    im1 = ax[1].imshow(regress, cmap=cmap, vmin=vmin, vmax=vmax)
    ax[1].set_title("Regression Map")
    ax[1].axis('off')
    fig.colorbar(im1, ax=ax[1], orientation='vertical', fraction=0.046, pad=0.04)
    
    # Combined (Binary * Regression)
    im2 = ax[2].imshow(np.ma.masked_where(combined < 0.2, combined), cmap=cmap, vmin=vmin, vmax=vmax)
    ax[2].set_title("Combined (Binary * Regression)")
    ax[2].axis('off')
    fig.colorbar(im2, ax=ax[2], orientation='vertical', fraction=0.046, pad=0.04)

    # Target
    im3 = ax[3].imshow(np.ma.masked_where(target < 0.2, target), cmap=cmap, vmin=vmin, vmax=vmax)
    ax[3].set_title("Target")
    ax[3].axis('off')
    fig.colorbar(im3, ax=ax[3], orientation='vertical', fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out)
    plt.close()

test_loader = dm.test_dataloader()
with open("/N/slate/tnn3/hoa/server_backup/utils/Data/vae/test_vae.json","r") as file:
    paths = json.load(file)

# Create output directory
output_dir = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/VAE/240x240/16c_log_norm/evaluation"
import os
os.makedirs(output_dir, exist_ok=True)
os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)

mse = mse_full = 0
mae = mae_full = 0
classification_log = {}
from tqdm import tqdm
step = 0
idx = -1
predicts = []
targets = []

with torch.no_grad():
    for img_orig in tqdm(test_loader):
        idx += 1
        logit = np.where(img_orig.cpu() >= 0.2, 1, 0).flatten()
        if logit.size == 0:
            continue
        
        # Prepare input the same way as train_2.py get_input()
        img_orig = img_orig.to(device)
        
        # Create regression channel: log1p normalized to [-1, 1]
        target_regress = torch.log1p(img_orig)
        log_max = torch.log1p(torch.tensor(MAX_VAE)).item()
        target_regress = 2 * (target_regress / log_max) - 1.0
        
        # Create binary channel: binary mask scaled
        target_binary = (img_orig != 0).float()
        target_binary = (2 * target_binary - 1) * SCALE
        
        # Concatenate [regression, binary]
        img_input = torch.cat([target_regress, target_binary], dim=1)
        
        # Model inference
        out = model(sample=img_input,
                    sample_posterior=False,
                    return_posterior=False).detach().cpu().numpy()
        
        bs = out.shape[0]
        img_orig_np = img_orig.detach().cpu().numpy()
        
        # Denormalize outputs the same way as train_2.py save_vis_step_end()
        # Channel 0: regression - denormalize from [-1, 1] back to original scale
        regress_map = np.expm1((out[:, 0:1, :, :] + 1) / 2 * log_max)
        
        # Channel 1: binary - threshold at 0
        binary_map = (out[:, 1:2, :, :] >= 0).astype(np.float32)
        
        # Combine: final_map = binary_map * regress_map
        combined_map = binary_map * regress_map
        
        # Use combined map for evaluation against target
        TP, FP, TN, FN = compute_tp_fp_tn_fn(img_orig_np, combined_map)
        mse += compute_mse(img_orig_np, combined_map, full=False)
        mse_full += compute_mse(img_orig_np, combined_map, full=True)
        mae += compute_mae(img_orig_np, combined_map, full=False)
        mae_full += compute_mae(img_orig_np, combined_map, full=True)
        step += 1
        
        classification_log["TP"] = classification_log.get("TP", 0) + TP
        classification_log["FP"] = classification_log.get("FP", 0) + FP
        classification_log["TN"] = classification_log.get("TN", 0) + TN
        classification_log["FN"] = classification_log.get("FN", 0) + FN
        
        # Collect predictions for correlation
        target_mask = np.where(img_orig_np >= 0.2, 1, 0) == 1
        predicts.extend(combined_map[target_mask].flatten())
        targets.extend(img_orig_np[target_mask].flatten())
        
        # Visualize samples
        for tmp in range(bs):
            binary = np.squeeze(binary_map[tmp, ...])
            regress = np.squeeze(regress_map[tmp, ...])
            combined = np.squeeze(combined_map[tmp, ...])
            target = np.squeeze(img_orig_np[tmp, ...])
            outpath = paths[idx].split("/")[-1].replace(".tif", ".png")
            visual(binary, regress, combined, target, 
                   f"{output_dir}/images/{outpath}")

log = {}
log["MSE"] = mse / step
log["MSE_full"] = mse_full / step
log["MAE"] = mae / step
log["MAE_full"] = mae_full / step
log["CC"] = compute_cc(np.array(targets), np.array(predicts))
log["CSI"] = compute_csi(classification_log["TP"], classification_log["FP"],
                         classification_log["TN"], classification_log["FN"])
log["BIAS"] = compute_bias(classification_log["TP"], classification_log["FP"],
                         classification_log["TN"], classification_log["FN"])
log["Precision"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FP"])
log["Recall"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FN"])
log["F1"] = 2*(log["Precision"]* log["Recall"])/(log["Precision"]+log["Recall"])

print("\n=== VAE Combine Evaluation Results ===")
for k, v in log.items():
    print(f"{k}: {v:.6f}")

metrics = []
value = []
for k, v in log.items():
    metrics.append(k)
    value.append(v)

df = pd.DataFrame({"Metrics": metrics, "Value": value})
df.to_excel(f"{output_dir}/test_results.xlsx", index=False)
print(f"\nResults saved to {output_dir}/test_results.xlsx")
print(f"Sample images saved to {output_dir}/images/")




