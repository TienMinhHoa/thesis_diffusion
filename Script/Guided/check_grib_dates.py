from osgeo import gdal
from datetime import datetime
from collections import defaultdict

ERA5_GRIB = "/N/scratch/tnn3/TMHOA/precipitation_nowcast/ERA5_full/w10m.grib"

print(f"Checking GRIB file: {ERA5_GRIB}")
print("="*80)

ds = gdal.Open(ERA5_GRIB)
if ds is None:
    print("ERROR: Cannot open GRIB file!")
    exit(1)

total_bands = ds.RasterCount
print(f"Total bands: {total_bands}\n")

# Collect all timestamps
timestamps = []
date_counts = defaultdict(int)
var_counts = defaultdict(int)

print("Scanning all bands...")
for i in range(1, total_bands + 1):
    band = ds.GetRasterBand(i)
    meta = band.GetMetadata()
    
    var = meta.get("GRIB_ELEMENT", "unknown")
    time_str = meta.get("GRIB_VALID_TIME")
    
    if time_str:
        dt = datetime.utcfromtimestamp(int(time_str))
        timestamps.append(dt)
        date_key = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
        date_counts[date_key] += 1
        var_counts[var] += 1

timestamps.sort()

print("\n" + "="*80)
print("SUMMARY:")
print(f"  Total valid timestamps: {len(timestamps)}")
print(f"  First timestamp: {timestamps[0]}")
print(f"  Last timestamp: {timestamps[-1]}")
print(f"  Date range: {(timestamps[-1] - timestamps[0]).days + 1} days")
print("="*80)

print("\nVariables found:")
for var, count in sorted(var_counts.items()):
    print(f"  {var}: {count} records")

print("\nFirst 10 dates:")
for i, (date, count) in enumerate(sorted(date_counts.items())[:10]):
    print(f"  {date}: {count} records")

print("\nLast 10 dates:")
for i, (date, count) in enumerate(sorted(date_counts.items())[-10:]):
    print(f"  {date}: {count} records")

# Check for date gaps
print("\nChecking for date gaps...")
dates_set = set(date_counts.keys())
first_date = timestamps[0]
last_date = timestamps[-1]
current = first_date
missing_dates = []

while current <= last_date:
    date_key = f"{current.year:04d}-{current.month:02d}-{current.day:02d}"
    if date_key not in dates_set:
        missing_dates.append(date_key)
    from datetime import timedelta
    current += timedelta(days=1)

if missing_dates:
    print(f"  Found {len(missing_dates)} missing dates!")
    if len(missing_dates) <= 20:
        print("  Missing dates:", missing_dates)
    else:
        print("  First 10 missing:", missing_dates[:10])
        print("  Last 10 missing:", missing_dates[-10:])
else:
    print("  No gaps found - all dates present!")

ds = None
