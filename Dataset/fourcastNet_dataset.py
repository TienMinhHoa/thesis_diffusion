import lightning as pl
from torch.utils.data import DataLoader, Dataset
from multiprocessing import Pool
import pandas as pd
import numpy as np
import cv2
import torch
from tqdm import tqdm
import json
from datetime import datetime, timedelta
import os


def get_next_time(datetime,len_seqs = 12):
    time_steps = [datetime + timedelta(hours = i) for i in range(len_seqs)]
    formatted_path = [t.strftime("/N/slate/tnn3/chipk/Radar/%Y/%m/%d/Radar_%Y%m%d%H.tif") for t in time_steps]
    return formatted_path

class FourCastNetDataset(Dataset):
    def __init__(self, datapath, seq_length = 12, preload = False):
        super().__init__()
        with open(datapath,"r") as file:
            self.paths = json.load(file)
        # self.paths = datapath
        self.seq_length = seq_length
        self.preload = preload
        self.extract_continuous_sequences()
        
            
        self.variables = [
             'U',
             'V',
             'T',
             'SP',
             'MSLP',
             'T850',
             'U1000',
             'V1000',
             'Z1000',
             'U850',
             'V850',
             'Z850',
             'U500',
             'V500',
             'Z500',
             'T500',
             'Z50' ,
             'RH500',
             'RH850',
             'TCWV']
        if self.preload:
            self.load_all()
        self.mean = np.load("/N/slate/tnn3/hoa/server_backup/Model/FourCastNet/global_means.npy")[0, range(20)]
        self.std = np.load("/N/slate/tnn3/hoa/server_backup/Model/FourCastNet/global_stds.npy")[0, range(20)]
    def read_image(self,paths):
        era_index = paths[-7]
        
        timestamps = datetime.strptime(era_index.split("/")[-1], "Radar_%Y%m%d%H.tif")
        year = str(timestamps.year)
        month = str(timestamps.month)
        day = str(timestamps.day)
        hour = str(timestamps.hour)
        data = []
        era_data = []
        if len(paths)<self.seq_length:
            return

        for var in self.variables:
            name = f"{var}_{year.zfill(2)}{month.zfill(2)}{day.zfill(2)}{hour.zfill(2)}0000.tif"
            root_folder = f"/N/scratch/tnn3/TMHOA/ERA5/ERA5_0.0104/{var}/{year.zfill(2)}/{month.zfill(2)}/{day.zfill(2)}" 
            era_dir = os.path.join(root_folder,name)
            img = cv2.imread(era_dir, cv2.IMREAD_UNCHANGED)
            era_data.append(img)
            
        for path in paths:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            img[img<0.2] = 0
            data.append(img)
        data.extend(era_data)
        return np.array(data)
    
    
    def extract_continuous_sequences(self):
        self.indices = []
        for idx, path in enumerate(self.paths):
            path = path.split("/")[-1]
            dt = datetime.strptime(path, "Radar_%Y%m%d%H.tif")
            seqs = get_next_time(dt, len_seqs = self.seq_length)
            flag = True
            for seq in seqs:
                if not os.path.exists(seq) or seq not in self.paths:
                    flag = False
                    break
            if flag:
                self.indices.append(idx)
        print(f"###### Complete filter seqs, have: {len(self.indices)} seqs #####")
    def load_all(self):
        all_seq_paths = []
        for index in self.indices:
            all_seq_paths.append(self.paths[index:index+self.seq_length])
        with Pool(16) as pool:
            self.data = list(tqdm(pool.imap(self.read_image, all_seq_paths), total=len(all_seq_paths)))
        self.data = [x for x in self.data if x is not None]
        print(f"Load all data, contains {len(self.data)} samples")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        data = torch.from_numpy(self.data[index])
        data[self.seq_length:,...] = (data[self.seq_length:,...]-self.mean)/self.std
        return data
    
class FourCastNetModule(pl.LightningDataModule):
    def __init__(self, 
                 train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                 bs = 1,
                 seq_len = 12,
                 train_phase = True):
        if train_phase:
            super(FourCastNetModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = FourCastNetDataset(train_path, seq_length=seq_len,preload=True)
            print("Prepare val dataset")
            self.val_dataset = FourCastNetDataset(val_path, seq_length=seq_len, preload=True)
            print("Prepare test dataset")
            self.test_path = FourCastNetDataset(test_path, seq_length=seq_len, preload=True)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)
            print(self.num_train_samples)
        else:
            super(FourCastNetModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = FourCastNetDataset(train_path, seq_length=seq_len,preload=False)
            print("Prepare val dataset")
            self.val_dataset = FourCastNetDataset(val_path, seq_length=seq_len, preload=False)
            print("Prepare test dataset")
            self.test_path = FourCastNetDataset(test_path, seq_length=seq_len, preload=True)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)

    def prepare_data(self):
        return super().prepare_data()
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_path, batch_size=self.batch_size)


if __name__== "__main__":
    dm = FourCastNetModule(
                    bs = 16,
                    seq_len = 12,
                    train_phase = True)
    train_dataset = dm.train_dataset
    
    for i in train_dataset:
        print(i.shape)
        # breakpoint()