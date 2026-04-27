import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import precision_recall_fscore_support
def compute_metrics(target, output):
    logit = np.where(target >= 0.2,1,0)
    mse = np.mean((target[logit==1] - output[logit==1]) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(target[logit==1] - output[logit==1]))
    cc = np.corrcoef(target[logit==1].flatten(), output[logit==1].flatten())[0, 1]
    v = ssim(target, output, data_range=output.max()-output.min())
    precision, recall, f1_score, _ = precision_recall_fscore_support(logit, np.where(output >= 0.2,1,0))
    return mse, rmse, mae, cc, v, precision, recall, f1_score


targets = []
preds = []
from tqdm import tqdm
def evaluate(paths):
    for path in tqdm(paths):
        data = np.load(path)
        target_ = data[2,...]
        out_ = data[3,...]
        targets.append(target_)
        preds.append(out_)
    target_ = np.concatenate([t.flatten() for t in targets])
    out_ = np.concatenate([p.flatten() for p in preds])

    mse, rmse, mae, cc, ssim_val, precision, recall, f1_score = compute_metrics(target_, out_)
    print(f"MSE: {mse}, RMSE: {rmse}, MAE: {mae}, CC: {cc}, SSIM: {ssim_val}, Precision: {precision}, Recall: {recall}, F1 Score: {f1_score}")

import os
paths = os.listdir("/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/UNet/npy")
evaluate([os.path.join("/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/UNet/npy", p) for p in paths])
    