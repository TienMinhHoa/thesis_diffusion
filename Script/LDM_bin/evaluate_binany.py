import numpy as np
import matplotlib.pyplot as plt
import json
import sys
from tqdm import tqdm
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.constant import *
from Dataset.ldm_dataset import LdmDataset
import os
from Evaluation.image_eval import *
from skimage.metrics import structural_similarity as ssim
import os
import cv2
import numpy as np
from Evaluation.image_eval import *
ds = LdmDataset(datapath = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_length=12,
                preload = True,
                size = 240)

BASE_PATH = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_240/binary/8c/predict_test_480/"

from Dataset.constant import *
def check_condition(img, threshold):
    logit_truth = np.where(img >= 0.2, 1, 0)
    ratio = np.sum(logit_truth)/(img.shape[0]*img.shape[1])
    if ratio >= threshold:
        return True
    return False

def check_threshold(img, range_ = (1,5)):
    max = img.max()
    if max > range_[1] or max < range_[0]:
        return False
    return True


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

#### calculate metrics

for step in range(1, 7):
    cnt = 0
    threshold = 0.2
    classification_log = {}
    predicts = []
    targets = []
    csi_pool = 0
    classification_log = {}
    print(f"Step {step} evaluation...")
    for i in tqdm(range(len(ds))):
        path = f"{BASE_PATH}/npy/{i//4}_{i%4}.npy"
        if os.path.exists(path) == False:
            continue
        cnt+=1
        pred = np.load(path).squeeze()[step-1,...]
        pred = (pred>=0).astype(float)
        truth = ds[i][6 + step - 1,...].squeeze().numpy()   
        ## calculate pooled csi
        truth_pooled = max_pool_2d(x = torch.tensor(truth).unsqueeze(0), pool = 16)
        pred_pooled = max_pool_2d(x =  torch.tensor(pred).unsqueeze(0), pool = 16)
        
        TP, FP, TN, FN = compute_tp_fp_tn_fn(truth, pred, threshold=threshold)
        TP_pooled, FP_pooled, TN_pooled, FN_pooled = compute_tp_fp_tn_fn(truth_pooled, pred_pooled, threshold=threshold)
           
        classification_log["TP_pooled"] = classification_log.get("TP_pooled",0) + TP_pooled
        classification_log["FP_pooled"] = classification_log.get("FP_pooled",0) + FP_pooled
        classification_log["TN_pooled"] = classification_log.get("TN_pooled",0) + TN_pooled
        classification_log["FN_pooled"] = classification_log.get("FN_pooled",0) + FN_pooled   
         
        predicts.extend(pred[np.where(truth>=threshold,1,0) == 1])
        targets.extend(truth[np.where(truth>=threshold,1,0) == 1])
        classification_log["TP"] = classification_log.get("TP",0) + TP
        classification_log["FP"] = classification_log.get("FP",0) + FP
        classification_log["TN"] = classification_log.get("TN",0) + TN
        classification_log["FN"] = classification_log.get("FN",0) + FN
  
    log = {}
    log["CSI"] = compute_csi(classification_log["TP"], classification_log["FP"],
                            classification_log["TN"], classification_log["FN"])
    log["BIAS"] = compute_bias(classification_log["TP"], classification_log["FP"],
                            classification_log["TN"], classification_log["FN"])
    log["Precision"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FP"])
    log["Recall"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FN"])
    log["F1"] = 2*(log["Precision"]* log["Recall"])/(log["Precision"]+log["Recall"])
    # log["CC"] = compute_cc(np.array(targets), np.array(predicts))

    
    csi_pool = compute_csi(classification_log["TP_pooled"], classification_log["FP_pooled"],
                            classification_log["TN_pooled"], classification_log["FN_pooled"])
    bias_pool = compute_bias(classification_log["TP_pooled"], classification_log["FP_pooled"],
                            classification_log["TN_pooled"], classification_log["FN_pooled"])
    precision_pool = classification_log["TP_pooled"]/(classification_log["TP_pooled"] + classification_log["FP_pooled"])
    recall_pool = classification_log["TP_pooled"]/(classification_log["TP_pooled"] + classification_log["FN_pooled"])
    f1_pool = 2*classification_log["TP_pooled"]/(2*classification_log["TP_pooled"] + classification_log["FP_pooled"] + classification_log["FN_pooled"])


    print("Pooled CSI (16x16):", csi_pool)
    print("Pooled BIAS:", bias_pool)
    print("Pooled Precision:", precision_pool)
    print("Pooled Recall:", recall_pool)
    print("Pooled F1:", f1_pool)
    for k,value in log.items():
        print(f"{k}: {value}")
        
    with open(f"{BASE_PATH}/log.txt", "a") as f:
        f.write(f"###################STEP {step}###############\n")
        for k,value in log.items():
            f.write(f"{k}: {value}\n")
        f.write(f"Pooled CSI (16x16): {csi_pool}\n")
        f.write(f"Pooled BIAS: {bias_pool}\n")
        f.write(f"Pooled Precision: {precision_pool}\n")
        f.write(f"Pooled Recall: {recall_pool}\n")
        f.write(f"Pooled F1: {f1_pool}\n")
        f.write("\n\n\n")


cnt = 0
threshold = 0.2
classification_log = {}
predicts = []
targets = []
csi_pool = 0
classification_log = {}
print(f"Overall evaluation...")
for i in tqdm(range(len(ds))):
    path = f"{BASE_PATH}/npy/{i//4}_{i%4}.npy"
    if os.path.exists(path) == False:
        continue
    cnt+=1
    pred = np.load(path).squeeze()
    truth = ds[i][6:,...].squeeze().numpy()   
    ## calculate pooled csi
    truth_pooled = max_pool_2d(x = torch.tensor(truth), pool = 16)
    pred_pooled = max_pool_2d(x =  torch.tensor(pred), pool = 16)
    
    TP, FP, TN, FN = compute_tp_fp_tn_fn(truth, pred, threshold=threshold)
    TP_pooled, FP_pooled, TN_pooled, FN_pooled = compute_tp_fp_tn_fn(truth_pooled, pred_pooled, threshold=threshold)
        
    classification_log["TP_pooled"] = classification_log.get("TP_pooled",0) + TP_pooled
    classification_log["FP_pooled"] = classification_log.get("FP_pooled",0) + FP_pooled
    classification_log["TN_pooled"] = classification_log.get("TN_pooled",0) + TN_pooled
    classification_log["FN_pooled"] = classification_log.get("FN_pooled",0) + FN_pooled   
        
    predicts.extend(pred[np.where(truth>=threshold,1,0) == 1])
    targets.extend(truth[np.where(truth>=threshold,1,0) == 1])
    classification_log["TP"] = classification_log.get("TP",0) + TP
    classification_log["FP"] = classification_log.get("FP",0) + FP
    classification_log["TN"] = classification_log.get("TN",0) + TN
    classification_log["FN"] = classification_log.get("FN",0) + FN
    
log = {}
log["CSI"] = compute_csi(classification_log["TP"], classification_log["FP"],
                        classification_log["TN"], classification_log["FN"])
log["BIAS"] = compute_bias(classification_log["TP"], classification_log["FP"],
                        classification_log["TN"], classification_log["FN"])
log["Precision"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FP"])
log["Recall"] = classification_log["TP"]/(classification_log["TP"] + classification_log["FN"])
log["F1"] = 2*(log["Precision"]* log["Recall"])/(log["Precision"]+log["Recall"])
log["CC"] = compute_cc(np.array(targets), np.array(predicts))


csi_pool = compute_csi(classification_log["TP_pooled"], classification_log["FP_pooled"],
                        classification_log["TN_pooled"], classification_log["FN_pooled"])
bias_pool = compute_bias(classification_log["TP_pooled"], classification_log["FP_pooled"],
                        classification_log["TN_pooled"], classification_log["FN_pooled"])
precision_pool = classification_log["TP_pooled"]/(classification_log["TP_pooled"] + classification_log["FP_pooled"])
recall_pool = classification_log["TP_pooled"]/(classification_log["TP_pooled"] + classification_log["FN_pooled"])
f1_pool = 2*classification_log["TP_pooled"]/(2*classification_log["TP_pooled"] + classification_log["FP_pooled"] + classification_log["FN_pooled"])


print("Pooled CSI (16x16):", csi_pool)
print("Pooled BIAS:", bias_pool)
print("Pooled Precision:", precision_pool)
print("Pooled Recall:", recall_pool)
print("Pooled F1:", f1_pool)
for k,value in log.items():
    print(f"{k}: {value}")
    
with open(f"{BASE_PATH}/log.txt", "a") as f:
    f.write(f"###################OVERALL###############\n")
    for k,value in log.items():
        f.write(f"{k}: {value}\n")
    f.write(f"Pooled CSI (16x16): {csi_pool}\n")
    f.write(f"Pooled BIAS: {bias_pool}\n")
    f.write(f"Pooled Precision: {precision_pool}\n")
    f.write(f"Pooled Recall: {recall_pool}\n")
    f.write(f"Pooled F1: {f1_pool}\n")

