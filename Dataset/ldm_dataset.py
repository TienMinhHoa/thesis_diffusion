import lightning as pl
from torch.utils.data import DataLoader, Dataset
from multiprocessing import Pool
import pandas as pd
import numpy as np
import cv2
cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
import torch
from tqdm import tqdm
import json
from datetime import datetime, timedelta
import os


def get_next_time(datetime,len_seqs = 12):
    time_steps = [datetime + timedelta(hours = i) for i in range(len_seqs)]
    formatted_path = [t.strftime("/N/slate/tnn3/chipk/Radar/%Y/%m/%d/Radar_%Y%m%d%H.tif") for t in time_steps]
    return formatted_path

class LdmDataset(Dataset):
    def __init__(self, datapath, seq_length = 12, preload = False, size = 480):
        super().__init__()
        with open(datapath,"r") as file:
            self.paths = json.load(file)
        # self.paths = datapath
        self.seq_length = seq_length
        self.preload = preload
        self.size = size
        self.extract_continuous_sequences()
        if self.preload:
            self.load_all()
        else:
            self.filter_all_seq_path()
            
    def read_image(self,paths):
        data = []
        if len(paths)<self.seq_length:
            return
        for path in paths:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if self.size != img.shape[0]:
                img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            # img = cv2.resize(img, (240, 240), interpolation=cv2.INTER_AREA)
            img[img<=0.2] = 0
            img = np.expand_dims(img, axis=-1)
            data.append(img)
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
        self.all_seq_paths = []
        for index in self.indices:
            self.all_seq_paths.append(self.paths[index:index+self.seq_length])
        with Pool(16) as pool:
            self.data = list(tqdm(pool.imap(self.read_image, self.all_seq_paths), total=len(self.all_seq_paths)))
        self.data = [x for x in self.data if x is not None]
        print(f"Load all data, contains {len(self.data)} samples")
        
    def filter_all_seq_path(self):
        self.all_seq_paths = []
        for index in self.indices:
            if len(self.paths[index:index+self.seq_length]) < self.seq_length:
                continue
            self.all_seq_paths.append(self.paths[index:index+self.seq_length])
        # self.all_seq_paths = self.all_seq_paths
        print(f"###### Complete filter seqs, have: {len(self.all_seq_paths)} seqs #####")
        
            
    def __len__(self):
        if self.preload:
            return len(self.data)
        return len(self.all_seq_paths)
    
    def __getitem__(self, index):
        if self.preload:
            data  =  torch.from_numpy(self.data[index])
            return data
        
        data = self.read_image(self.all_seq_paths[index])
        data  =  torch.from_numpy(data)
        return data
    
class LdmModule(pl.LightningDataModule):
    def __init__(self, 
                 train_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 val_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json", 
                 test_path = "/N/slate/tnn3/hoa/server_backup/utils/Data/sample.json",
                 bs = 1,
                 seq_len = 12,
                 train_phase = True,
                 size = 480,
                preload = True):
        if train_phase:
            super(LdmModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = LdmDataset(train_path, seq_length=seq_len,preload=preload, size=size)
            print("Prepare val dataset")
            self.val_dataset = LdmDataset(val_path, seq_length=seq_len, preload=preload, size=size)
            print("Prepare test dataset")
            self.test_path = LdmDataset(test_path, seq_length=seq_len, preload=preload, size=size)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)
            print(self.num_train_samples)
        else:
            super(LdmModule, self).__init__()
            print("Prepare train dataset")
            self.train_dataset = LdmDataset(train_path, seq_length=seq_len,preload=False, size = size)
            print("Prepare val dataset")
            self.val_dataset = LdmDataset(val_path, seq_length=seq_len, preload=False, size=size)
            print("Prepare test dataset")
            self.test_path = LdmDataset(test_path, seq_length=seq_len, preload=preload, size=size)
            self.batch_size = bs
            self.num_train_samples = len(self.train_dataset)

    def prepare_data(self):
        return super().prepare_data()
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True,
                          pin_memory =True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size)

    def test_dataloader(self):
        return DataLoader(self.test_path, batch_size=self.batch_size)


if __name__== "__main__":
   dm = LdmModule(bs = 1)
   print(type(dm))
#    for i in train:
#        print(i.shape)