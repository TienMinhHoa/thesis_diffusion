import torch.nn.functional as F
import torch
def max_pool_2d(x, pool):
    """
    x: (bs, time, h, w)
    pool: int (4 or 16)
    """
    # max over neighborhood
    x = F.max_pool2d(x, kernel_size=pool, stride=pool, padding=0)
    return x.numpy()



import numpy as np
import matplotlib.pyplot as plt
import json
import sys
from tqdm import tqdm
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ldm_dataset import LdmDataset

ds = LdmDataset(datapath = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_length=12,
                preload = True)



import os
from Evaluation.image_eval import *
csi_pool = 0
cnt=0
threshold = 0.1
classification_pool_log = {}
for i in tqdm(range(len(ds))):
    path = f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/OUT6/diff_latent/09_01_300/predict_save/npy/{i//4}_{i%4}.npy"
    # path = f"/N/scratch/tnn3/kepco/Code/LearnDiff/context_6_pred_1/npy/{i}.npy"
    if os.path.exists(path) == False:
        continue
    pred = np.load(path).squeeze()
    # pred = pred / 4
    
    truth = ds[i][6:,...].squeeze().numpy()
    cnt+=1
    truth = max_pool_2d(x = torch.tensor(truth), pool = 16)
    pred = max_pool_2d(x =  torch.tensor(pred), pool = 16)
    
    TP, FP, TN, FN = compute_tp_fp_tn_fn(truth, pred, threshold=threshold)
    
    classification_pool_log["TP"] = classification_pool_log.get("TP",0) + TP
    classification_pool_log["FP"] = classification_pool_log.get("FP",0) + FP
    classification_pool_log["TN"] = classification_pool_log.get("TN",0) + TN
    classification_pool_log["FN"] = classification_pool_log.get("FN",0) + FN
csi_pool = compute_csi(classification_pool_log["TP"], classification_pool_log["FP"],
                         classification_pool_log["TN"], classification_pool_log["FN"])
print("Pooled CSI (16x16):", csi_pool)