import json
import hydroeval as he
import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import sys
import os
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Evaluation.image_eval import *
import cv2
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
from skimage.metrics import structural_similarity as ssim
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


with open("/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/heavy_rain_test.json", "r") as f:
    data = json.load(f)
pred_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/80_regress/260225234011/predictions_rename"

# breakpoint()
def generate_next_step(filename):
    timestamp = datetime.strptime(filename, "Radar_%Y%m%d%H.tif")
    next_timestamps = [timestamp + timedelta(hours=i) for i in range(6)]
    next_filenames = [f"/N/slate/tnn3/chipk/Radar/{ts.year}/{ts.month:02d}/{ts.day:02d}/Radar_{ts.strftime('%Y%m%d%H')}.tif" for ts in next_timestamps]
    for next_filename in next_filenames:
        if next_filename not in data:
            return None
    return next_filenames

def load_data(predict_path, ground_truth_paths):
    if not os.path.exists(predict_path):
        return None, None
    predict = np.load(predict_path)
    ground_truth = []
    for gt_path in ground_truth_paths:
        gt = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
        gt = cv2.resize(gt, (80, 80), interpolation=cv2.INTER_AREA)
        ground_truth.append(gt)
    ground_truth = np.array(ground_truth)
    return predict, ground_truth

from tqdm import tqdm
predicts = []
ground_truths = []
for path in tqdm(data):
    filename = path.split("/")[-1]
    next_filenames = generate_next_step(filename)
    if next_filenames is None:
        continue
    predict_path = f"{pred_path}/{filename.split('.')[0]}.npy"
    predict, ground_truth = load_data(predict_path, next_filenames)
    if predict is None or ground_truth is None:
        continue
    predicts.append(predict)
    ground_truths.append(ground_truth)
    
predicts = np.array(predicts).squeeze() ### shape (bs, time, h, w) ######
ground_truths = np.array(ground_truths).squeeze() ### shape (bs, time, h, w) ######

for step in range(6):
    predict_step = predicts[:, step, :, :]
    ground_truth_step = ground_truths[:, step, :, :]
    predict_step_pool = max_pool_2d(torch.from_numpy(predict_step), pool=4)
    ground_truth_step_pool = max_pool_2d(torch.from_numpy(ground_truth_step), pool=4)
    ###### start to evaluate ######

all_results = []
threshold = 0.2

for step in range(6):
    print(f"Step {step+1} evaluation...")
    predict_step = predicts[:, step, :, :]
    ground_truth_step = ground_truths[:, step, :, :]
    
    predict_step_pool = max_pool_2d(torch.from_numpy(predict_step), pool=16)
    ground_truth_step_pool = max_pool_2d(torch.from_numpy(ground_truth_step), pool=16)
    
    classification_log = {}
    
    TP, FP, TN, FN = compute_tp_fp_tn_fn(ground_truth_step, predict_step, threshold=threshold)
    TP_pooled, FP_pooled, TN_pooled, FN_pooled = compute_tp_fp_tn_fn(ground_truth_step_pool, predict_step_pool, threshold=threshold)
    
    classification_log["TP"] = TP
    classification_log["FP"] = FP
    classification_log["TN"] = TN
    classification_log["FN"] = FN
    
    classification_log["TP_pooled"] = TP_pooled
    classification_log["FP_pooled"] = FP_pooled
    classification_log["TN_pooled"] = TN_pooled
    classification_log["FN_pooled"] = FN_pooled
    
    mask = np.where(ground_truth_step >= threshold, 1, 0) == 1
    preds_masked = predict_step[mask]
    targets_masked = ground_truth_step[mask]
    
    # SSIM calculation (average over batch)
    ssim_val = 0
    cnt = predict_step.shape[0]
    for b in range(cnt):
        ssim_val += ssim(ground_truth_step[b], predict_step[b], data_range=predict_step[b].max()-predict_step[b].min())
    
    log = {}
    log["CSI"] = compute_csi(classification_log["TP"], classification_log["FP"], classification_log["TN"], classification_log["FN"])
    log["BIAS"] = compute_bias(classification_log["TP"], classification_log["FP"], classification_log["TN"], classification_log["FN"])
    log["Precision"] = classification_log["TP"] / (classification_log["TP"] + classification_log["FP"] + 1e-6)
    log["Recall"] = classification_log["TP"] / (classification_log["TP"] + classification_log["FN"] + 1e-6)
    log["F1"] = 2 * (log["Precision"] * log["Recall"]) / (log["Precision"] + log["Recall"] + 1e-6)
    
    if len(targets_masked) > 0:
        log["CC"] = compute_cc(targets_masked, preds_masked)
        log["mkge"] = he.evaluator(he.kgeprime, preds_masked, targets_masked)[0, 0]
    else:
        log["CC"] = np.nan
        log["mkge"] = np.nan
        
    csi_pool = compute_csi(classification_log["TP_pooled"], classification_log["FP_pooled"], classification_log["TN_pooled"], classification_log["FN_pooled"])
    bias_pool = compute_bias(classification_log["TP_pooled"], classification_log["FP_pooled"], classification_log["TN_pooled"], classification_log["FN_pooled"])
    precision_pool = classification_log["TP_pooled"] / (classification_log["TP_pooled"] + classification_log["FP_pooled"] + 1e-6)
    recall_pool = classification_log["TP_pooled"] / (classification_log["TP_pooled"] + classification_log["FN_pooled"] + 1e-6)
    f1_pool = 2 * (precision_pool * recall_pool) / (precision_pool + recall_pool + 1e-6)
    
    mae = compute_mae(targets_masked, preds_masked, full=False) if len(targets_masked) > 0 else np.nan
    rmse = compute_rmse(targets_masked, preds_masked, full=False) if len(targets_masked) > 0 else np.nan
    mse = rmse ** 2 if len(targets_masked) > 0 else np.nan
    
    print("Pooled CSI (16x16):", csi_pool)
    print("Pooled BIAS:", bias_pool)
    print("Pooled Precision:", precision_pool)
    print("Pooled Recall:", recall_pool)
    print("Pooled F1:", f1_pool)
    print("mae:", mae)
    print("rmse:", rmse)
    print("ssim:", ssim_val / cnt if cnt > 0 else np.nan)
    for k, value in log.items():
        print(f"{k}: {value}")
        
    step_result = {
        "Step": f"Step_{step+1}",
        "CSI": log["CSI"],
        "BIAS": log["BIAS"],
        "Precision": log["Precision"],
        "Recall": log["Recall"],
        "F1": log["F1"],
        "CC": log["CC"],
        "Pooled_CSI": csi_pool,
        "Pooled_BIAS": bias_pool,
        "Pooled_Precision": precision_pool,
        "Pooled_Recall": recall_pool,
        "Pooled_F1": f1_pool,
        "MAE": mae,
        "RMSE": rmse,
        "MSE": mse,
        "SSIM": ssim_val / cnt if cnt > 0 else np.nan,
        "mkge": log["mkge"],
    }
    all_results.append(step_result)

print("Overall evaluation...")
predict_pool = max_pool_2d(torch.from_numpy(predicts), pool=16)
ground_truth_pool = max_pool_2d(torch.from_numpy(ground_truths), pool=16)

TP, FP, TN, FN = compute_tp_fp_tn_fn(ground_truths, predicts, threshold=threshold)
TP_pooled, FP_pooled, TN_pooled, FN_pooled = compute_tp_fp_tn_fn(ground_truth_pool, predict_pool, threshold=threshold)

mask = np.where(ground_truths >= threshold, 1, 0) == 1
preds_masked = predicts[mask]
targets_masked = ground_truths[mask]

ssim_val = 0
cnt = predicts.shape[0] * predicts.shape[1]
for b in range(predicts.shape[0]):
    for s in range(predicts.shape[1]):
        ssim_val += ssim(ground_truths[b, s], predicts[b, s], data_range=predicts[b, s].max()-predicts[b, s].min())

log = {}
log["CSI"] = compute_csi(TP, FP, TN, FN)
log["BIAS"] = compute_bias(TP, FP, TN, FN)
log["Precision"] = TP / (TP + FP + 1e-6)
log["Recall"] = TP / (TP + FN + 1e-6)
log["F1"] = 2 * (log["Precision"] * log["Recall"]) / (log["Precision"] + log["Recall"] + 1e-6)

if len(targets_masked) > 0:
    log["CC"] = compute_cc(targets_masked, preds_masked)
    log["mkge"] = he.evaluator(he.kgeprime, preds_masked, targets_masked)[0, 0]
else:
    log["CC"] = np.nan
    log["mkge"] = np.nan

csi_pool = compute_csi(TP_pooled, FP_pooled, TN_pooled, FN_pooled)
bias_pool = compute_bias(TP_pooled, FP_pooled, TN_pooled, FN_pooled)
precision_pool = TP_pooled / (TP_pooled + FP_pooled + 1e-6)
recall_pool = TP_pooled / (TP_pooled + FN_pooled + 1e-6)
f1_pool = 2 * (precision_pool * recall_pool) / (precision_pool + recall_pool + 1e-6)

mae = compute_mae(targets_masked, preds_masked, full=False) if len(targets_masked) > 0 else np.nan
rmse = compute_rmse(targets_masked, preds_masked, full=False) if len(targets_masked) > 0 else np.nan
mse = rmse ** 2 if len(targets_masked) > 0 else np.nan

print("Pooled CSI (16x16):", csi_pool)
print("Pooled BIAS:", bias_pool)
print("Pooled Precision:", precision_pool)
print("Pooled Recall:", recall_pool)
print("Pooled F1:", f1_pool)
print("mae:", mae)
print("rmse:", rmse)
print("ssim:", ssim_val / cnt if cnt > 0 else np.nan)
for k, value in log.items():
    print(f"{k}: {value}")

overall_result = {
    "Step": "Overall",
    "CSI": log["CSI"],
    "BIAS": log["BIAS"],
    "Precision": log["Precision"],
    "Recall": log["Recall"],
    "F1": log["F1"],
    "CC": log["CC"],
    "Pooled_CSI": csi_pool,
    "Pooled_BIAS": bias_pool,
    "Pooled_Precision": precision_pool,
    "Pooled_Recall": recall_pool,
    "MAE": mae,
    "RMSE": rmse,
    "MSE": mse,
    "SSIM": ssim_val / cnt if cnt > 0 else np.nan,
    "mkge": log["mkge"],
}
all_results.append(overall_result)

import pandas as pd
df_results = pd.DataFrame(all_results)
df_results.to_csv(f"{pred_path}/evaluation_heavy_rain_results.csv", index=False)
print(f"\\nResults saved to {pred_path}/evaluation_heavy_rain_results.csv")
    
    
    


