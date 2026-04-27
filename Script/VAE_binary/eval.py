# from train import VAESEVIRPLModule
import torch
import sys
import numpy as np
sys.path.append("/home/student/hoa/server_backup")
from Model.VAE.autoencoder_kl import AutoencoderKL
from Dataset.autoencoder_dataset import PrecipitationModule
from omegaconf import OmegaConf
from Evaluation.image_eval import compute_mae, compute_mse, compute_tp_fp_tn_fn, compute_bias, compute_csi, compute_cc
import pandas as pd
import matplotlib.pyplot as plt
import json

device = "cuda:2" if torch.cuda.is_available() else "cpu"
oc_from_file = OmegaConf.load("/home/student/hoa/server_backup/OUT/VAE/30x30x32_more_data/cfg.yaml")

state_dict = torch.load("/home/student/hoa/server_backup/OUT/VAE/30x30x32_more_data/checkpoints/epoch=148.ckpt", 
                        map_location=device)['state_dict']

new_dict = {}
for k,v in state_dict.items():
    if "loss" in k:
        continue
    new_key = k.replace("torch_nn_module.","")
    new_dict[new_key] = v

# state_dict = torch.load("/home/student/hoa/server_backup/temp/vae.pt", 
#                         map_location=device)

model_cfg = oc_from_file["model"]
model = AutoencoderKL(
            down_block_types=model_cfg["down_block_types"],
            in_channels=model_cfg["in_channels"],
            # sample_size=model_cfg["sample_size"],  # not used
            block_out_channels=model_cfg["block_out_channels"],
            act_fn=model_cfg["act_fn"],
            latent_channels=model_cfg["latent_channels"],
            up_block_types=model_cfg["up_block_types"],
            norm_num_groups=model_cfg["norm_num_groups"],
            layers_per_block=model_cfg["layers_per_block"],
            out_channels=model_cfg["out_channels"], ).to(device)

model.load_state_dict(new_dict)

dm = PrecipitationModule(train_path = "/home/student/hoa/Precipitation_nowcasting/Lib/utils/all_trainpath_nonan.json",
                   val_path = "/home/student/hoa/Precipitation_nowcasting/Lib/utils/all_valpath_nonan.json",
                   test_path = "/home/student/hoa/Precipitation_nowcasting/Lib/utils/all_testpath_nonan.json",
                   bs = 2,
                   train_phase = False)
def visual(decode, target, out):
    vmin = min(decode.min(), target.min())
    vmax = max(decode.max(), target.max())
    cmap = plt.cm.jet
    fig, ax = plt.subplots(nrows=1, ncols=2)
    im0 = ax[0].imshow(np.ma.masked_where(decode < 0.2, decode), cmap=cmap, vmin=vmin, vmax=vmax)
    ax[0].set_title("Decoder")
    ax[0].axis('off')
    fig.colorbar(im0, ax=ax[0], orientation='vertical', fraction=0.046, pad=0.04)

    im1 = ax[1].imshow(np.ma.masked_where(target < 0.2, target), cmap=cmap, vmin=vmin, vmax=vmax)
    ax[1].set_title("Target")
    ax[1].axis('off')
    fig.colorbar(im1, ax=ax[1], orientation='vertical', fraction=0.046, pad=0.04)

    plt.savefig(out)
    plt.close()
test_loader = dm.test_dataloader()
with open("/home/student/hoa/Precipitation_nowcasting/Lib/utils/all_testpath_nonan.json","r") as file:
    paths = json.load(file)
mse = mse_full = 0
mae = mae_full = 0
classification_log = {}
from tqdm import tqdm
step = 0
idx = -1
predicts = targets = []
for img in tqdm(test_loader):
    idx+=1
    logit = np.where(img.cpu() >= 0.2, 1, 0).flatten()
    if logit.size == 0:
        continue
    img = img.to(device) 
    out = model(sample = img,
                sample_posterior = False,
                return_posterior = False).detach().cpu().numpy()
    bs = out.shape[0]
    img = img.detach().cpu().numpy()
    TP, FP, TN, FN = compute_tp_fp_tn_fn(img, out)
    mse += compute_mse(img, out, full = False)
    mse_full += compute_mse(img, out, full = True)
    mae += compute_mae(img, out, full = False)
    mae_full += compute_mae(img, out, full = True)
    step +=1
    
    classification_log["TP"] = classification_log.get("TP",0) + TP
    classification_log["FP"] = classification_log.get("FP",0) + FP
    classification_log["TN"] = classification_log.get("TN",0) + TN
    classification_log["FN"] = classification_log.get("FN",0) + FN
    
    # print(classification_log)
    # breakpoint()
    
    
    for tmp in range(bs):
        pred = np.squeeze(out[tmp,...])
        target = np.squeeze(img[tmp, ...])
        outpath = paths[idx].split("/")[-1].replace(".tif",".png")
        visual(pred, target, f"/home/student/hoa/server_backup/OUT/VAE/30x30x32_more_data/img_out/{outpath}")
    # print(out.shape)
    # breakpoint()
    predicts.extend(out[np.where(img>=0.2,1,0) == 1])
    targets.extend(img[np.where(img>=0.2,1,0) == 1])
    # break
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
metrics = []
value = []
for k,v in log.items():
    metrics.append(k)
    value.append(v)

df = pd.DataFrame({"Metrics":metrics, "Value": value})
df.to_excel("/home/student/hoa/server_backup/OUT/VAE/30x30x32_more_data/test.xlsx")




