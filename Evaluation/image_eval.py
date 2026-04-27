import numpy as np
from scipy.stats import pearsonr
def compute_tp_fp_tn_fn(truth, pred, threshold = 0.2):
    truth = np.where(truth > threshold, 1, 0).flatten()
    pred = np.where(pred > threshold, 1, 0).flatten()
    TP = np.sum((truth == 1) & (pred == 1))
    FP = np.sum((truth == 0) & (pred == 1))
    TN = np.sum((truth == 0) & (pred == 0))
    FN = np.sum((truth == 1) & (pred == 0))
    return TP, FP, TN, FN

def compute_csi(TP, FP, TN, FN):
    return TP / (TP + FP + FN)

def compute_bias(TP, FP, TN, FN):
    return (TP + FP)/(TP + FN)
    
    
def compute_mse(target, pred, full = True):
    if full == False:
        # Compute mse on the rain point
        logit = np.where(target>0.1,1,0)
    else:
        # Compute mse on the whole image
        logit = np.ones_like(target)
        # print(logit.shape)
        # breakpoint()
    pred = pred[logit == 1].flatten()
    
    target = target[logit == 1].flatten()
    # breakpoint()
    if pred.size == 0 or target.size == 0:
        return 0
    
    return np.mean((target - pred)**2)

def compute_rmse(target, pred, full = True):
    return np.sqrt(compute_mse(target, pred, full))

def compute_mae(target, pred, full = True):
    if full == False:
        # Compute mse on the rain point
        logit = np.where(target>0.2,1,0)
    else:
        # Compute mse on the whole image
        logit = np.ones_like(target)
    pred = pred[logit == 1].flatten()
    target = target[logit == 1].flatten()
    if pred.size == 0 or target.size == 0:
        return 0
    
    return np.mean(np.abs(target - pred))

def compute_cc(target, pred):
    pred = pred.flatten()
    target = target.flatten()
    cc, _ = pearsonr(target, pred)
    return cc