import cv2
from tqdm import tqdm
import os
import numpy as np
variables = [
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
years = ['2020','2021','2022']
stats_mean = {}
for var in tqdm(variables):
    sum = 0
    cnt = 0
    for year in years:
        for month in [str(i) for i in range(1,13)]:
            for day in [str(i) for i in range(1,32)]:
                for hour in range(0,24,1):
                    name = f"{var}_{str(year).zfill(2)}{str(month).zfill(2)}{str(day).zfill(2)}{str(hour).zfill(2)}0000.tif"
                    root_folder = f"/N/scratch/tnn3/TMHOA/ERA5/ERA5_0.0104/{var}/{str(year).zfill(2)}/{str(month).zfill(2)}/{str(day).zfill(2)}" 
                    era_dir = os.path.join(root_folder,name)
                    if not os.path.exists(era_dir):
                        continue
                    img = cv2.imread(era_dir, cv2.IMREAD_UNCHANGED)
                    
                    sum+=np.sum(img)
                    cnt+=1
    mean = sum /(480*480*cnt)
    stats_mean[var] = mean
                    
                    
import pandas as pd
df = pd.DataFrame.from_dict(stats_mean, orient='index', columns=['mean'])
df.to_excel('/N/slate/tnn3/hoa/server_backup/temp/era_mean.xlsx')