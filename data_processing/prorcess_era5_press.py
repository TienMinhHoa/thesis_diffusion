from osgeo import gdal, osr
gdal.DontUseExceptions()
from tqdm import tqdm
from datetime import datetime, timedelta

import numpy as np
import os
import pygrib
from multiprocessing import Pool

# list of dataset name


def process_era5_press(timestamp):
    ds_names = {
        'Z': 'Geopotential',
    }
    prs_level = [50]
    year = timestamp.year
    month = timestamp.month
    day = timestamp.day
    for level in prs_level:
        print('Processing year ' + str(year) + ' level ' + str(level))
        # path to grib
        grib_path = f'/N/slate/tnn3/hoa/ERA5/press_level_{year}{str(month).zfill(2)}{str(day).zfill(2)}_{level}.grib'
        print(grib_path)
        grib_ds = pygrib.open(grib_path)
        print("GRIB loaded!")
        # get metadata
        _gdal = gdal.Open(grib_path, gdal.GA_ReadOnly)
        driver = gdal.GetDriverByName('GTiff')
        nodata = - 9999
        src_geotransform = _gdal.GetGeoTransform()
        src_projection = _gdal.GetProjection()

        for short_name, full_name in ds_names.items():
            print('Processing', full_name, level)
            
            # path to raw data
            raw_folder = r'/N/scratch/tnn3/TMHOA/ERA5/ERA5_0.0104_raw/' + short_name + str(level) + '/'
            if not os.path.exists(raw_folder):
                os.makedirs(raw_folder)
                
            # desired output
            dst_folder = r'/N/scratch/tnn3/TMHOA/ERA5/ERA5_0.0104/' + short_name + str(level) + '/'
            if not os.path.exists(dst_folder):
                os.makedirs(dst_folder)
            
            grbs = grib_ds.select(name=full_name, level=level)
            print(len(grbs))
            # process each image
            for grb in tqdm(grbs):    
                # get data
                src_arr = np.array(grb.values)
                # datetime
                _year = grb.year
                _month = grb.month
                _day = grb.day
                _hour = grb.hour
                _step = grb.step
                
                _datetime = datetime(_year, _month, _day, _hour) + timedelta(hours=_step) # data datetime
                
                _year = _datetime.strftime('%Y')
                _month = _datetime.strftime('%m')
                _day = _datetime.strftime('%d')
                _hour = _datetime.strftime('%H')
                time_str = _datetime.strftime('%Y%m%d%H%M%S')
                
                # export data to GeoTIFF (raw)
                dst_path = raw_folder + _year + '/' + _month + '/' + _day + '/' + short_name + str(level) + '_' + time_str + '.tif'
                if not os.path.exists(os.path.dirname(dst_path)):
                    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                
                dst_data = driver.Create(
                    dst_path,
                    src_arr.shape[1],
                    src_arr.shape[0],
                    1,
                    gdal.GDT_Float32,
                    options=['COMPRESS=LZW']
                )
                dst_data.SetProjection(src_projection)
                dst_data.SetGeoTransform(src_geotransform)
                dst_data.GetRasterBand(1).WriteArray(src_arr)
                dst_data.GetRasterBand(1).SetNoDataValue(nodata)
                dst_data.FlushCache()
                dst_data = None
                
                # crop to btb 4km 1h
                src_path = dst_path
                dst_path = dst_folder + _year + '/' + _month + '/' + _day + '/' + short_name + str(level) + '_' + time_str + '.tif'
                if not os.path.exists(os.path.dirname(dst_path)):
                    os.makedirs(os.path.dirname(dst_path))
                
                gdal.Warp(
                    dst_path,
                    src_path,
                    format = "GTiff",
                    dstSRS = "+proj=longlat +ellps=WGS84 +datum=WGS84 +no_defs",
                    xRes = 0.010417, yRes = -0.010417,
                    # outputBounds = (101, 6.48, 111, 24),
                    resampleAlg = "nearest",
                    creationOptions = ['COMPRESS=LZW'],
                )
        
    print(f'{year} {level} {full_name} done!')
        
    grib_ds.close()
timestamps = []    
for year in [2020,2021,2022,2023]:
    start = datetime(year, 1, 1, 0, 0, 0)
    end = datetime(year, 12, 31, 23, 59, 59)
    step = timedelta(days=1)
    current = start
    while current <= end:
        timestamps.append(current)
        current += step
# print(timestamps)
with Pool(30) as p:
    list(tqdm(p.imap(process_era5_press, timestamps), total=len(timestamps)))