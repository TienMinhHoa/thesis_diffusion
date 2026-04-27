import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")

from Dataset.ldm_dataset import LdmDataset
import os
from tqdm import tqdm

dataset = LdmDataset("/N/slate/tnn3/hoa/server_backup/utils/Data/LDM/test.json", 
                      seq_length=12, 
                      preload=False, 
                      size=80)

a = dataset.all_seq_paths
base_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM_image/8c/predict_test_160/npy"
files = os.listdir(base_path)
for file in tqdm(files):
    tail = file.split(".")[1]
    number = file.split(".")[0]
    number1 = number.split("_")[0]
    number2 = number.split("_")[1]
    list_files = a[int(number1)*4+int(number2)][6].split("/")[-1].split(".")[0]
    file_name = f"{list_files}.{tail}"
    os.rename(os.path.join(base_path, file), os.path.join(base_path, file_name))

# import numpy as np
# base_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/80_regress/260225234011/targets"
# new_path = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ConvLSTM/80_regress/260225234011/targets_rename"
# os.makedirs(new_path, exist_ok=True)
# files = os.listdir(base_path)
# files = sorted(files)
# for file in tqdm(files):
#     data = np.load(os.path.join(base_path, file))
#     # breakpoint()
    
#     tail = file.split(".")[1]
#     number = file.split(".")[0]
#     number = number.split("_")[1]
#     list_files1 = a[int(number)*2][6].split("/")[-1].split(".")[0]
#     list_files2 = a[int(number)*2+1][6].split("/")[-1].split(".")[0]
#     file_name1 = f"{list_files1}.{tail}"
#     file_name2 = f"{list_files2}.{tail}"
#     np.save(os.path.join(new_path, file_name1), data[0])
#     np.save(os.path.join(new_path, file_name2), data[1])