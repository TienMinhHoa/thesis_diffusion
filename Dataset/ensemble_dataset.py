import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset
from Dataset.ldm_dataset import LdmDataset
from multiprocessing import Pool
import pandas as pd
import numpy as np
import cv2
import torch
from tqdm import tqdm
import json
device = "cuda" if torch.cuda.is_available() else "cpu"
class EnsembleDataset(Dataset):
    def __init__(self, datapath, phase = "train"):
        super().__init__()
        self.ldm_dataset = LdmDataset(datapath, seq_length=12, preload=False)
        self.phase = phase
    def __len__(self):
        if self.phase == "train":
            return len(self.ldm_dataset.all_seq_paths[:-2])
        return len(self.ldm_dataset.all_seq_paths)

    def __getitem__(self, index):
        input_conv, target_conv = self.load_convLSTM_data(index)
        input_ldm = self.load_ldm_data(index)

        return input_ldm, \
               torch.from_numpy(input_conv.astype(np.float32)), \
               torch.from_numpy(target_conv.astype(np.float32)), \

    def load_convLSTM_data(self,index):
        seq_paths = self.ldm_dataset[index]
        input_paths = seq_paths[:6,...]
        target_paths = seq_paths[6,...]
        return input_paths, target_paths
    
    def load_ldm_data(self,index):
        if self.phase == "train":
            path = f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/out1_x0/predict/npy/{index//4}_{index%4}.npy"
        else:
            path = f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/LDM/out1_x0/npy/{index//2}_{index%2}.npy"
        img = np.load(path)
        img[img<0] = 0
        return torch.from_numpy(img.astype(np.float32))

    
    def __getitem__(self, index):
        input_conv, target_conv = self.load_convLSTM_data(index)
        input_ldm = self.load_ldm_data(index)

        return input_ldm, \
               input_conv, \
              target_conv, \
               
    
    
class EnsembleModule(pl.LightningDataModule):
    def __init__(self, 
                 train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                 bs = 1,
                 ):
        super().__init__()
        self.train_dataset = EnsembleDataset(train_path)
        self.val_dataset = EnsembleDataset(val_path)
        self.test_dataset = EnsembleDataset(test_path, phase = "test")
        self.batch_size = bs
        self.num_train_samples = len(self.train_dataset)
        print(self.num_train_samples)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, 
                          num_workers=16)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers = 16)


if __name__== "__main__":
    datamodule  = EnsembleModule()
    train_load = datamodule.train_dataloader()
    for idx, data in enumerate(train_load):
        input_ldm, input_conv, target_conv = data
        print(input_ldm.shape)
        print(input_conv.shape)
        print(target_conv.shape)
        break
    
    