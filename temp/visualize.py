import cv2 
import numpy as np
import matplotlib.pyplot as plt
import json
import sys
from tqdm import tqdm
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from Dataset.ldm_dataset import LdmDataset

from Dataset.constant import *

SIZE = 80
file_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/80_regress/260225234011/predictions_rename/Radar_2023092603.npy"
# file_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_image/8c/predict_test_160/npy/Radar_2023092603.npy"
ds = LdmDataset(datapath = "/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json",
                seq_length=12,
                preload = False,
                size = SIZE)

# a = ds.all_seq_paths[239*4]

# a = ds.all_seq_paths[183*4+3]
for i in ds.all_seq_paths:
    if i[6].split("/")[-1] == file_path.split("/")[-1].replace(".npy", ".tif"):
        a = i
        break

def plot_1x6(images,
             vmin=0, vmax=30,
             cmap='jet',
             title_prefix='sample',
             save_path=None):
    
    assert images.shape[0] == 6, "Cần đúng 6 ảnh"

    fig, axes = plt.subplots(1, 6, figsize=(18, 3), constrained_layout=True)

    im = None
    for i in range(6):
        cmap = plt.cm.jet
        cmap.set_bad(color='white')
        x = np.ma.masked_where(images[i] <= 0.2, images[i])
        ax = axes[i]
        im = ax.imshow(x, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'{title_prefix} {i}', fontsize=12)

    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label('Value')

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


context = []
target = []
import cv2
for i in range(6):
    img_context = cv2.imread(a[i], cv2.IMREAD_UNCHANGED)
    img_context = cv2.resize(img_context, (SIZE,SIZE), interpolation=cv2.INTER_AREA)
    context.append(img_context)
    img_target = cv2.imread(a[i+6], cv2.IMREAD_UNCHANGED)
    img_target = cv2.resize(img_target, (SIZE,SIZE), interpolation=cv2.INTER_AREA)
    target.append(img_target)
    
vmax = max(np.max(context), np.max(target))
vmin = min(np.min(context), np.min(target))
plot_1x6(np.array(context), vmin=vmin, vmax=vmax, title_prefix='Context Images',
         save_path = "/N/slate/tnn3/hoa/server_backup/temp/visual/context.jpg")
plot_1x6(np.array(target), vmin=vmin, vmax=vmax, title_prefix='Target Images',
         save_path = "/N/slate/tnn3/hoa/server_backup/temp/visual/target.jpg")

predict = np.load(file_path)
predict = predict.squeeze()

plot_1x6(predict, vmin=vmin, vmax=vmax, title_prefix='Predicted Images',
         save_path = "/N/slate/tnn3/hoa/server_backup/temp/visual/predict.jpg")
