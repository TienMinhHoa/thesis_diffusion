from osgeo import gdal
from pathlib import Path
from datetime import datetime
import rasterio
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
from pykrige.ok import OrdinaryKriging

REF_TIF = "/N/slate/tnn3/chipk/Radar/2020/06/01/Radar_2020060100.tif"

with rasterio.open(REF_TIF) as ref:
    ref_crs = ref.crs.to_wkt()  # Convert to WKT string
    ref_transform = ref.transform
    ref_width = ref.width
    ref_height = ref.height
    ref_bounds = ref.bounds

ERA5_GRIB = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ERA5_full/precipitation_potential_evaporation_rate.grib"
OUT_ROOT_CROPPED = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/preprocessed_era5_cropped")
OUT_ROOT_KRIGING = Path("/N/scratch/tnn3/TMHOA/precipitation_nowcast/preprocessed_era5_kriging")

ds = gdal.Open(ERA5_GRIB)
print("start cropping and Kriging...")

def process_band(args):
    """Process a single band from the GRIB file with Kriging interpolation"""
    i, grib_path, ref_crs, ref_bounds, ref_width, ref_height, ref_transform, out_root_cropped, out_root_kriging = args
    ds_local = gdal.Open(grib_path)
    band = ds_local.GetRasterBand(i)
    meta = band.GetMetadata()

    var = meta.get("GRIB_ELEMENT", "unknown")
    time_str = meta.get("GRIB_VALID_TIME")
    if time_str is None:
        return None

    dt = datetime.utcfromtimestamp(int(time_str))

    # Tạo đường dẫn cho 2 outputs
    cropped_dir = out_root_cropped / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}"
    cropped_dir.mkdir(parents=True, exist_ok=True)
    cropped_file = cropped_dir / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"
    
    kriging_dir = out_root_kriging / var / f"{dt.year:04d}" / f"{dt.month:02d}" / f"{dt.day:02d}"
    kriging_dir.mkdir(parents=True, exist_ok=True)
    kriging_file = kriging_dir / f"{var}_{dt.year:04d}{dt.month:02d}{dt.day:02d}{dt.hour:02d}.tif"

    # Lấy bounds của GRIB
    gt = ds_local.GetGeoTransform()
    grib_minx = gt[0]
    grib_maxy = gt[3]
    grib_maxx = gt[0] + gt[1] * ds_local.RasterXSize
    grib_miny = gt[3] + gt[5] * ds_local.RasterYSize
    
    # Tính intersection bounds (chỉ lấy phần overlap)
    overlap_minx = max(grib_minx, ref_bounds.left)
    overlap_miny = max(grib_miny, ref_bounds.bottom)
    overlap_maxx = min(grib_maxx, ref_bounds.right)
    overlap_maxy = min(grib_maxy, ref_bounds.top)
    
    # Kiểm tra có overlap không
    if overlap_minx >= overlap_maxx or overlap_miny >= overlap_maxy:
        # Không có overlap, bỏ qua
        return None

    # tạo VRT cho từng band
    vrt = gdal.BuildVRT(
        "",
        ds_local,
        bandList=[i]
    )

    # Crop với WarpOptions - chỉ phần overlap, giữ nguyên độ phân giải GRIB
    warp_options = gdal.WarpOptions(
        format='GTiff',
        srcSRS='EPSG:4326',
        dstSRS='EPSG:4326',  # Giữ nguyên CRS của GRIB
        outputBounds=(overlap_minx, overlap_miny, overlap_maxx, overlap_maxy),
        resampleAlg='near',  # Không resample, chỉ crop
        srcNodata=None,
        dstNodata=-9999,
        multithread=True,
    )
    
    result = gdal.Warp(str(cropped_file), vrt, options=warp_options)
    if result:
        result = None  # Close dataset
    else:
        return None
    
    # Đọc dữ liệu đã crop và thực hiện Kriging
    try:
        with rasterio.open(cropped_file) as src:
            data = src.read(1)
            temp_transform = src.transform
            temp_crs = src.crs
        
        # Kiểm tra có dữ liệu hợp lệ không
        mask = (data != -9999) & (~np.isnan(data))
        valid_count = np.count_nonzero(mask)
        
        if valid_count > 20:  # Cần ít nhất 20 điểm để kriging
            rows, cols = np.where(mask)
            
            # Chuyển đổi pixel coordinates sang geographic coordinates
            xs, ys = rasterio.transform.xy(temp_transform, rows, cols)
            values = data[rows, cols]
            
            # Tạo lưới đích với độ phân giải cao hơn (resolution của REF)
            x_grid = np.linspace(overlap_minx, overlap_maxx, int((overlap_maxx - overlap_minx) / ref_transform.a))
            y_grid = np.linspace(overlap_miny, overlap_maxy, int((overlap_maxy - overlap_miny) / abs(ref_transform.e)))
            
            try:
                # Thực hiện Kriging interpolation
                OK = OrdinaryKriging(
                    xs, ys, values,
                    variogram_model='spherical',
                    verbose=False,
                    enable_plotting=False,
                    nlags=6
                )
                
                z, ss = OK.execute('grid', x_grid, y_grid)
                
                # Tính transform mới cho output
                new_transform = rasterio.transform.from_bounds(
                    overlap_minx, overlap_miny, overlap_maxx, overlap_maxy,
                    len(x_grid), len(y_grid)
                )
                
                # Lưu kết quả Kriging
                with rasterio.open(
                    kriging_file,
                    'w',
                    driver='GTiff',
                    height=len(y_grid),
                    width=len(x_grid),
                    count=1,
                    dtype=z.dtype,
                    crs=temp_crs,
                    transform=new_transform,
                    nodata=-9999
                ) as dst:
                    # Flip y_grid vì kriging trả về ngược
                    dst.write(np.flipud(z), 1)
                    
            except Exception as e:
                # Nếu Kriging thất bại, không tạo file kriging
                pass
    
    except Exception as e:
        # Nếu có lỗi khi đọc file crop
        return None
    
    return (cropped_file, kriging_file if kriging_file.exists() else None)

# Process bands in parallel with tqdm
total_bands = ds.RasterCount
max_workers = 64  # Adjust based on your system

# Chuẩn bị arguments cho mỗi band
args_list = [
    (i, ERA5_GRIB, ref_crs, ref_bounds, ref_width, ref_height, ref_transform, OUT_ROOT_CROPPED, OUT_ROOT_KRIGING)
    for i in range(1, total_bands + 1)
]

# Sử dụng multiprocessing Pool với tqdm
with Pool(processes=max_workers) as pool:
    results = list(tqdm(
        pool.imap(process_band, args_list),
        total=len(args_list),
        desc="Cropping + Kriging"
    ))
