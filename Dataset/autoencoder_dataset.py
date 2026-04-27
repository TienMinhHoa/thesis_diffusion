import lightning as pl
import sys
sys.path.append("/N/slate/tnn3/hoa/server_backup")
from torch.utils.data import DataLoader, Dataset
from multiprocessing import Pool
import pandas as pd
import numpy as np
import cv2
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
import torch
from tqdm import tqdm
import json
from Dataset.constant import *
device = "cuda" if torch.cuda.is_available() else "cpu"
class RadarDataset(Dataset):
    def __init__(self, datapath, preload = False, size=480, norm = False):
        super().__init__()
        with open(datapath,"r") as file:
            self.paths = json.load(file)
        self.preload = preload
        self.size = size
        self.norm = norm
        if self.preload:
            self.load_all()
            
    def read_image(self,path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if self.size != 480:
            img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img[img<0.2] = 0
        img = np.expand_dims(img, axis=0)
        if self.norm:
            img = (img - MEAN_VAE) / STD_VAE
        return torch.from_numpy(img.astype(np.float32))
    
    def load_all(self):
        with Pool(32) as pool:
            self.data = list(tqdm(pool.imap(self.read_image, self.paths), total=len(self.paths)))
    
    def __len__(self):
        return len(self.paths)
    
    def __getitem__(self, index):
        if self.preload == False:
            return self.read_image(self.paths[index])
        return self.data[index]
    
    
class PrecipitationModule(pl.LightningDataModule):
    def __init__(self, 
                 train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                 bs = 1,
                 train_phase = True,
                 size = 480, norm = False):
        if train_phase:
            super(PrecipitationModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = RadarDataset(train_path,preload=False, size=size, norm=norm)
            print("Prepare val dataset")
            self.val_dataset = RadarDataset(val_path, preload=False, size=size, norm=norm)
            print("Prepare test dataset")
            self.test_path = RadarDataset(test_path, preload=False, size=size, norm=norm)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)
            print(self.num_train_samples)
        else:
            super(PrecipitationModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = RadarDataset(train_path,preload=False, size=size, norm=norm)
            print("Prepare val dataset")
            self.val_dataset = RadarDataset(val_path, preload=False, size=size, norm=norm)
            print("Prepare test dataset")
            self.test_path = RadarDataset(test_path, preload=True, size=size, norm=norm)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)
            print(self.num_train_samples)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_path, batch_size=self.batch_size)


if __name__== "__main__":
    datamodule  = PrecipitationModule()
    
    