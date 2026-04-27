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
from metpy.calc import specific_humidity_from_dewpoint
from metpy.units import units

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
        # breakpoint()
        if len(paths)<self.seq_length:
            return
        for path in paths:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            try:
                if self.size != img.shape[0]:
                    img = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_AREA)
            except:
                print(f"Error loading image: {path}")
                exit(1)
                return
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
    
    
    def convert_filename_to_datetime(self, filename):
        dt = datetime.strptime(filename, "Radar_%Y%m%d%H.tif")
        return dt
        
    def filter_all_seq_path(self):
        self.all_seq_paths = []
        for index in self.indices:
            if len(self.paths[index:index+self.seq_length]) < self.seq_length:
                continue
            self.all_seq_paths.append(self.paths[index:index+self.seq_length])
        # self.all_seq_paths = self.all_seq_paths
        print(f"###### Complete filter seqs, have: {len(self.all_seq_paths)} seqs #####")
        self.d_paths = []
        self.press_paths = []
        self.u10_paths = []
        self.v10_paths = []
        self.u100_paths = []
        self.v100_paths = []
        self.ET_paths = []
        for path_seq in tqdm(self.all_seq_paths):
            d_seq = []
            press_seq = []
            u10_seq = []
            v10_seq = []
            u100_seq = []
            v100_seq = []
            ET_seq = []
            for path in path_seq:
                dt = self.convert_filename_to_datetime(path.split("/")[-1])
                d_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/2d/{dt.year}/{dt.month:02d}/{dt.day:02d}/2d_{dt.strftime('%Y%m%d%H')}.tif")
                press_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/sp/{dt.year}/{dt.month:02d}/{dt.day:02d}/sp_{dt.strftime('%Y%m%d%H')}.tif")
                
                
                u10_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/10u/{dt.year}/{dt.month:02d}/{dt.day:02d}/10u_{dt.strftime('%Y%m%d%H')}.tif")
                v10_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/10v/{dt.year}/{dt.month:02d}/{dt.day:02d}/10v_{dt.strftime('%Y%m%d%H')}.tif")
                u100_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/100u/{dt.year}/{dt.month:02d}/{dt.day:02d}/100u_{dt.strftime('%Y%m%d%H')}.tif")
                v100_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/100v/{dt.year}/{dt.month:02d}/{dt.day:02d}/100v_{dt.strftime('%Y%m%d%H')}.tif")
                ET_seq.append(f"/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging/e/{dt.year}/{dt.month:02d}/{dt.day:02d}/e_{dt.strftime('%Y%m%d%H')}.tif")
            self.d_paths.append(d_seq)
            self.press_paths.append(press_seq)
            self.u10_paths.append(u10_seq)
            self.v10_paths.append(v10_seq)
            self.u100_paths.append(u100_seq)
            self.v100_paths.append(v100_seq)
            self.ET_paths.append(ET_seq)
            
        print("##### Complete filter additional data paths #####")
    def __len__(self):
        if self.preload:
            return len(self.data)
        return len(self.all_seq_paths)
    
    def __getitem__(self, index):
        if self.preload:
            data  =  torch.from_numpy(self.data[index])
            return data
        
        data = self.read_image(self.all_seq_paths[index])
        data_d = self.read_image(self.d_paths[index])
        data_press = self.read_image(self.press_paths[index])
        
        # Khai báo giá trị kèm đơn vị
        pressure = data_press * units.hPa
        dewpoint = (data_d-273.15) * units.degC
        
        data_q = specific_humidity_from_dewpoint(pressure, dewpoint)*1000
        data_u10 = self.read_image(self.u10_paths[index])
        data_v10 = self.read_image(self.v10_paths[index])
        data_u100 = self.read_image(self.u100_paths[index])
        data_v100 = self.read_image(self.v100_paths[index])
        data_ET = self.read_image(self.ET_paths[index])
        data  =  torch.from_numpy(data)
        data_q = torch.from_numpy(data_q.magnitude)
        data_u10  =  torch.from_numpy(data_u10)
        data_v10  =  torch.from_numpy(data_v10)
        data_u100  =  torch.from_numpy(data_u100)
        data_v100  =  torch.from_numpy(data_v100)   
        data_ET  =  torch.from_numpy(data_ET)
        return data, {
            "q": data_q,
            "u10": data_u10,
            "v10": data_v10,
            "u100": data_u100,
            "v100": data_v100,
            "ET": data_ET
        }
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
                          num_workers=2,
                          pin_memory =True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size,num_workers=2)

    def test_dataloader(self):
        return DataLoader(self.test_path, batch_size=self.batch_size,num_workers=2)


if __name__== "__main__":
   dm = LdmModule(bs = 1)
   print(type(dm))
#    for i in train:
#        print(i.shape)