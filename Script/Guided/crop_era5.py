from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
import pygrib
import rasterio
from rasterio.transform import from_bounds
import warnings
import logging

# Tắt warnings
warnings.filterwarnings('ignore')
logging.getLogger('rasterio').setLevel(logging.ERROR)

# Cấu hình
REF_TIF = "/N/slate/tnn3/chipk/Radar/2020/06/01/Radar_2020060100.tif"
ERA5_GRIB = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ERA5_full/evaporation.grib"
OUT_ROOT = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_cropped")
MAX_WORKERS = 64

# Chỉ xử lý từ ngày này trở đi
START_DATE = datetime(2022, 12, 1)

# Đọc reference bounds
with rasterio.open(REF_TIF) as ref:
    ref_bounds = ref.bounds

print("Counting total messages...")
grbs = pygrib.open(ERA5_GRIB)
total_messages = len(list(grbs))
grbs.close()
print(f"Total messages: {total_messages}")


def check_if_file_exists(var, dt, out_root):
    """Check if output file exists"""
    output_file = out_root / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}" / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"
    return output_file.exists()


def crop_message(args):
    """Crop GRIB message về đúng khu vực reference"""
    i, grib_path, ref_bounds, out_root = args
    
    try:
        # Đọc message từ GRIB
        grbs = pygrib.open(grib_path)
        grb = grbs.message(i)
        
        # Lấy metadata
        var = grb.shortName
        dt = grb.validDate
        
        # Skip nếu trước START_DATE
        if dt < START_DATE:
            grbs.close()
            return ("skipped", None)
        
        # Check nếu file đã tồn tại
        if check_if_file_exists(var, dt, out_root):
            grbs.close()
            return ("exists", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}")
        
        # Lấy data và coordinates
        data = grb.values
        lats, lons = grb.latlons()
        grbs.close()
        
        # Lấy bbox của GRIB data
        grib_minx, grib_maxx = float(lons.min()), float(lons.max())
        grib_miny, grib_maxy = float(lats.min()), float(lats.max())
        
        # Tính intersection với reference bounds
        overlap_minx = max(grib_minx, ref_bounds.left)
        overlap_miny = max(grib_miny, ref_bounds.bottom)
        overlap_maxx = min(grib_maxx, ref_bounds.right)
        overlap_maxy = min(grib_maxy, ref_bounds.top)
        
        # Check overlap
        if overlap_minx >= overlap_maxx or overlap_miny >= overlap_maxy:
            return ("skipped", None)
        
        # Tạo mask để crop data về khu vực overlap
        mask_region = (
            (lons >= overlap_minx) & (lons <= overlap_maxx) &
            (lats >= overlap_miny) & (lats <= overlap_maxy)
        )
        
        # Kiểm tra có dữ liệu trong region không
        if not mask_region.any():
            return ("skipped", None)
        
        # Tìm indices của region
        rows, cols = np.where(mask_region)
        if len(rows) == 0:
            return ("skipped", None)
        
        row_min, row_max = rows.min(), rows.max() + 1
        col_min, col_max = cols.min(), cols.max() + 1
        
        # Crop data
        data_cropped = data[row_min:row_max, col_min:col_max]
        lats_cropped = lats[row_min:row_max, col_min:col_max]
        lons_cropped = lons[row_min:row_max, col_min:col_max]
        
        # Tính bounds thực tế của cropped data
        actual_minx = float(lons_cropped.min())
        actual_maxx = float(lons_cropped.max())
        actual_miny = float(lats_cropped.min())
        actual_maxy = float(lats_cropped.max())
        
        # Tạo output path
        output_dir = out_root / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"
        
        # Tính transform cho cropped data
        height, width = data_cropped.shape
        output_transform = from_bounds(
            actual_minx, actual_miny, actual_maxx, actual_maxy,
            width, height
        )
        
        # Lưu kết quả
        with rasterio.open(
            output_file,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype=data_cropped.dtype,
            crs='EPSG:4326',
            transform=output_transform,
            nodata=-9999,
            compress='lzw'
        ) as dst:
            dst.write(data_cropped, 1)
        
        return ("processed", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}")
        
    except Exception as e:
        return ("failed", f"Message {i} - Error: {str(e)}")


# Chuẩn bị arguments
args_list = [
    (i, ERA5_GRIB, ref_bounds, OUT_ROOT)
    for i in range(1, total_messages + 1)
]

print(f"Cropping {len(args_list)} messages with {MAX_WORKERS} workers...")

# Xử lý song song
with Pool(processes=MAX_WORKERS) as pool:
    results = list(tqdm(
        pool.imap(crop_message, args_list),
        total=len(args_list),
        desc="Cropping ERA5 data",
        unit="msg"
    ))

# Tổng kết
exists_count = sum(1 for status, _ in results if status == "exists")
processed_count = sum(1 for status, _ in results if status == "processed")
failed_count = sum(1 for status, _ in results if status == "failed")
skipped_count = sum(1 for status, _ in results if status == "skipped")

print("\n" + "="*70)
print("CROP SUMMARY:")
print(f"  ✓ Already exists: {exists_count}")
print(f"  ✓ Newly processed: {processed_count}")
print(f"  ✗ Failed: {failed_count}")
print(f"  - Skipped: {skipped_count}")
print(f"  = Total: {len(results)}")
print("="*70)

if failed_count > 0:
    print("\nFailed files:")
    for status, msg in results:
        if status == "failed" and msg:
            print(f"  - {msg}")
