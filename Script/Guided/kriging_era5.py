from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from pykrige.ok import OrdinaryKriging
import rasterio
from rasterio.transform import from_bounds
import warnings
import logging

# Tắt warnings
warnings.filterwarnings('ignore')
logging.getLogger('rasterio').setLevel(logging.ERROR)

# Cấu hình
REF_TIF = "/N/slate/tnn3/chipk/Radar/2020/06/01/Radar_2020060100.tif"
INPUT_ROOT = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_cropped")
OUTPUT_ROOT = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/era_kriging")
MAX_WORKERS = 64

# Chỉ xử lý từ ngày này trở đi
START_DATE = datetime(2022, 12, 1)

# Đọc reference resolution
with rasterio.open(REF_TIF) as ref:
    ref_transform = ref.transform
    ref_bounds = ref.bounds

print("Scanning cropped files...")


def check_if_output_exists(input_file, output_root):
    """Check if kriging output file exists"""
    rel_path = input_file.relative_to(INPUT_ROOT)
    output_file = output_root / rel_path
    return output_file.exists()


def kriging_interpolate(args):
    """Nội suy Kriging từ file cropped"""
    input_file, ref_transform, ref_bounds, output_root = args
    
    try:
        # Check nếu output đã tồn tại
        if check_if_output_exists(input_file, output_root):
            return ("exists", input_file.name)
        
        # Đọc cropped data
        with rasterio.open(input_file) as src:
            data = src.read(1)
            src_transform = src.transform
            src_bounds = src.bounds
            src_crs = src.crs
        
        # Lọc valid data points
        mask_valid = (~np.isnan(data)) & (np.isfinite(data)) & (data != -9999)
        valid_count = np.count_nonzero(mask_valid)
        
        if valid_count < 20:
            return ("skipped", f"{input_file.name} - Not enough valid points ({valid_count})")
        
        # Extract valid points và coordinates
        rows, cols = np.where(mask_valid)
        values = data[mask_valid]
        
        # Convert pixel coords sang geographic coords
        xs = src_transform.c + cols * src_transform.a
        ys = src_transform.f + rows * src_transform.e
        
        # Tính intersection với reference bounds
        overlap_minx = max(src_bounds.left, ref_bounds.left)
        overlap_miny = max(src_bounds.bottom, ref_bounds.bottom)
        overlap_maxx = min(src_bounds.right, ref_bounds.right)
        overlap_maxy = min(src_bounds.top, ref_bounds.top)
        
        # Tạo output grid với resolution của reference
        out_width = int((overlap_maxx - overlap_minx) / ref_transform.a)
        out_height = int((overlap_maxy - overlap_miny) / abs(ref_transform.e))
        
        # Giới hạn kích thước
        out_width = min(out_width, 2000)
        out_height = min(out_height, 2000)
        
        if out_width < 10 or out_height < 10:
            return ("skipped", f"{input_file.name} - Output too small")
        
        x_grid = np.linspace(overlap_minx, overlap_maxx, out_width)
        y_grid = np.linspace(overlap_miny, overlap_maxy, out_height)
        
        # Kriging interpolation
        try:
            OK = OrdinaryKriging(
                xs, ys, values,
                variogram_model='spherical',
                verbose=False,
                enable_plotting=False,
                nlags=6
            )
            z, ss = OK.execute('grid', x_grid, y_grid)
        except Exception as e:
            return ("failed", f"{input_file.name} - Kriging error: {str(e)}")
        
        # Tạo output path (giữ nguyên structure)
        rel_path = input_file.relative_to(INPUT_ROOT)
        output_file = output_root / rel_path
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Tính transform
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
            crs=src_crs,
            transform=output_transform,
            nodata=-9999,
            compress='lzw'
        ) as dst:
            dst.write(np.flipud(z), 1)
        
        return ("processed", input_file.name)
        
    except Exception as e:
        return ("failed", f"{input_file.name} - Error: {str(e)}")


# Tìm tất cả cropped files
all_files = sorted(INPUT_ROOT.rglob("*.tif"))

# Filter files từ START_DATE trở đi (dựa vào path: YYYY/MM/DD)
cropped_files = []
for f in all_files:
    try:
        # Extract year/month từ path structure: .../YYYY/MM/DD/file.tif
        parts = f.parts
        year = int(parts[-4])
        month = int(parts[-3])
        file_date = datetime(year, month, 1)
        if file_date >= START_DATE:
            cropped_files.append(f)
    except:
        continue

print(f"Found {len(cropped_files)} cropped files (from {START_DATE.strftime('%Y-%m')} onwards)")

if len(cropped_files) == 0:
    print("No cropped files found! Please run crop_era5.py first.")
    exit(1)

# Chuẩn bị arguments
args_list = [
    (f, ref_transform, ref_bounds, OUTPUT_ROOT)
    for f in cropped_files
]

print(f"Kriging interpolation with {MAX_WORKERS} workers...")

# Xử lý song song
with Pool(processes=MAX_WORKERS) as pool:
    results = list(tqdm(
        pool.imap(kriging_interpolate, args_list),
        total=len(args_list),
        desc="Kriging interpolation",
        unit="file"
    ))

# Tổng kết
exists_count = sum(1 for status, _ in results if status == "exists")
processed_count = sum(1 for status, _ in results if status == "processed")
failed_count = sum(1 for status, _ in results if status == "failed")
skipped_count = sum(1 for status, _ in results if status == "skipped")

print("\n" + "="*70)
print("KRIGING SUMMARY:")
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
