from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from pykrige.ok import OrdinaryKriging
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
ERA5_GRIB = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ERA5_full/w10m.grib"
OUT_ROOT = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging")
MAX_WORKERS = 64

# Đọc reference bounds và resolution
with rasterio.open(REF_TIF) as ref:
    ref_bounds = ref.bounds
    ref_transform = ref.transform
    ref_crs = ref.crs

print("Counting total messages...")
grbs = pygrib.open(ERA5_GRIB)
total_messages = len(list(grbs))
grbs.close()
print(f"Total messages: {total_messages}")


def check_if_file_exists(var, dt, out_root):
    """Check if output file exists"""
    output_file = out_root / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}" / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"
    return output_file.exists()


def process_message(args):
    """Process a single GRIB message with Kriging interpolation using 100% pygrib"""
    i, grib_path, ref_bounds, ref_transform, ref_crs, out_root = args
    
    try:
        # Đọc message từ GRIB bằng pygrib
        grbs = pygrib.open(grib_path)
        grb = grbs.message(i)
        
        # Lấy metadata
        var = grb.shortName
        dt = grb.validDate
        
        # Check nếu file đã tồn tại
        if check_if_file_exists(var, dt, out_root):
            grbs.close()
            return ("exists", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}")
        
        # Lấy data và coordinates từ pygrib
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
        
        # Tạo mask để lọc data trong overlap region
        mask_region = (
            (lons >= overlap_minx) & (lons <= overlap_maxx) &
            (lats >= overlap_miny) & (lats <= overlap_maxy)
        )
        
        # Lọc valid data points (không phải NaN và trong region)
        mask_valid = mask_region & (~np.isnan(data)) & (np.isfinite(data))
        valid_count = np.count_nonzero(mask_valid)
        
        if valid_count < 20:
            return ("skipped", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d} - Not enough valid points")
        
        # Extract valid points
        lons_valid = lons[mask_valid]
        lats_valid = lats[mask_valid]
        values_valid = data[mask_valid]
        
        # Tạo output grid với resolution của reference
        out_width = int((overlap_maxx - overlap_minx) / ref_transform.a)
        out_height = int((overlap_maxy - overlap_miny) / abs(ref_transform.e))
        
        # Giới hạn kích thước output để tránh quá lớn
        out_width = min(out_width, 2000)
        out_height = min(out_height, 2000)
        
        x_grid = np.linspace(overlap_minx, overlap_maxx, out_width)
        y_grid = np.linspace(overlap_miny, overlap_maxy, out_height)
        
        # Kriging interpolation
        try:
            OK = OrdinaryKriging(
                lons_valid, lats_valid, values_valid,
                variogram_model='spherical',
                verbose=False,
                enable_plotting=False,
                nlags=6
            )
            z, ss = OK.execute('grid', x_grid, y_grid)
        except Exception as e:
            return ("failed", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d} - Kriging error: {str(e)}")
        
        # Tạo output path
        output_dir = out_root / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_file = output_dir / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"
        
        # Tính transform cho output
        output_transform = from_bounds(
            overlap_minx, overlap_miny, overlap_maxx, overlap_maxy,
            out_width, out_height
        )
        
        # Lưu kết quả
        with rasterio.open(
            output_file,
            'w',
            driver='GTiff',
            height=out_height,
            width=out_width,
            count=1,
            dtype=z.dtype,
            crs='EPSG:4326',
            transform=output_transform,
            nodata=-9999,
            compress='lzw'
        ) as dst:
            dst.write(np.flipud(z), 1)
        
        return ("processed", f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}")
        
    except Exception as e:
        return ("failed", f"Message {i} - Error: {str(e)}")


# Chuẩn bị arguments
args_list = [
    (i, ERA5_GRIB, ref_bounds, ref_transform, ref_crs, OUT_ROOT)
    for i in range(1, total_messages + 1)
]

print(f"Processing {len(args_list)} messages with {MAX_WORKERS} workers...")

# Xử lý song song với multiprocessing
with Pool(processes=MAX_WORKERS) as pool:
    results = list(tqdm(
        pool.imap(process_message, args_list),
        total=len(args_list),
        desc="Processing ERA5 data",
        unit="msg"
    ))

# Tổng kết
exists_count = sum(1 for status, _ in results if status == "exists")
processed_count = sum(1 for status, _ in results if status == "processed")
failed_count = sum(1 for status, _ in results if status == "failed")
skipped_count = sum(1 for status, _ in results if status == "skipped")

print("\n" + "="*70)
print("SUMMARY:")
print(f"  ✓ Already exists (skipped): {exists_count}")
print(f"  ✓ Newly processed: {processed_count}")
print(f"  ✗ Failed: {failed_count}")
print(f"  - Skipped (no data/overlap): {skipped_count}")
print(f"  = Total messages: {len(results)}")
print("="*70)

# In ra các file failed nếu có
if failed_count > 0:
    print("\nFailed files:")
    for status, msg in results:
        if status == "failed" and msg:
            print(f"  - {msg}")

