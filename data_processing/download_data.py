import os
import cdsapi
import multiprocessing


def download_era5_single(timestamp):
    # Define the dataset and request parameters
    year = timestamp.year
    month = timestamp.month
    day = timestamp.day
    print(timestamp)
    dataset = "reanalysis-era5-single-levels"
    request = {
        "product_type": ["reanalysis"],
        "year": [f'{year}'],
        "month": [str(month).zfill(2)],
        "day": [str(day).zfill(2)],
        'time': [str(i).zfill(2) + ':00' for i in range(24)],
        "data_format": "grib",
        "download_format": "unarchived",
        "variable": [
           "total_precipitation"
        ],
        "area": [21.19, 103.36, 16.39, 108.16]
    }
    
    dst_path = f'/N/slate/tnn3/hoa/ERA5/TP_single_level_{year}{str(month).zfill(2)}{str(day).zfill(2)}.grib'
    if os.path.exists(dst_path):
        print(f"File for year {year} already exists. Skipping download.")
        return
    
    client = cdsapi.Client()
    client.retrieve(dataset, request, dst_path)
    return


def download_era5_press(timestamp):
    # Define the dataset and request parameters
    dataset = "reanalysis-era5-pressure-levels"
    year = timestamp.year
    month = timestamp.month
    day = timestamp.day
    request = {
        "product_type": ["reanalysis"],
        "year": [f'{year}'],
        "month": [str(month).zfill(2)],
        "day": [str(day).zfill(2)],
        'time': [str(i).zfill(2) + ':00' for i in range(24)],
        "data_format": "grib",
        "download_format": "unarchived",
        "variable": [
            "geopotential",
        ],
        "pressure_level": [f'{50}'],
        "area": [21.19, 103.36, 16.39, 108.16]
    }
    
    dst_path = f'/N/slate/tnn3/hoa/ERA5/press_level_{year}{str(month).zfill(2)}{str(day).zfill(2)}_{50}.grib'
    if os.path.exists(dst_path):
        print(f"File for year {year} already exists. Skipping download.")
        return
    client = cdsapi.Client()
    client.retrieve(dataset, request, dst_path)
    return

# pool = multiprocessing.Pool(20)
# pool.starmap(download_era5_press, [(year, press_level) for year in range(2019, 2024) for press_level in [250, 500, 850]])
# pool = multiprocessing.Pool(8)
# pool.starmap(download_era5_single, [(year,) for year in range(2019, 2024)])
from datetime import datetime, timedelta
from multiprocessing import Pool
from tqdm import tqdm
if __name__ == "__main__":
    years = [2020,2021,2022,2023]
    
    for year in years:
        start = datetime(year, 1, 1, 0, 0, 0)
        end = datetime(year, 12, 31, 23, 59, 59)
        step = timedelta(days=1)
        timestamps = []
        current = start
        while current <= end:
            timestamps.append(current)
            current += step
        with Pool(3) as pool:
            list(tqdm(pool.imap(download_era5_single,timestamps), total = len(timestamps)))
        