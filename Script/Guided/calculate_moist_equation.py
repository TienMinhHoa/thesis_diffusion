from metpy.calc import specific_humidity_from_dewpoint
from metpy.units import units
import cv2
dewpoint = cv2.imread("/N/scratch/tnn3/TMHOA/precipitation_nowcast/preprocessed_era5_kriging/2D/2020/01/01/2D_2020010100.tif",cv2.IMREAD_UNCHANGED)
pressure = cv2.imread("/N/scratch/tnn3/TMHOA/precipitation_nowcast/preprocessed_era5_kriging/SP/2020/01/01/SP_2020010100.tif", cv2.IMREAD_UNCHANGED)

# Khai báo giá trị kèm đơn vị
pressure = pressure * units.hPa
dewpoint = (dewpoint-273.15) * units.degC

# Tính toán
specific_humidity = specific_humidity_from_dewpoint(pressure, dewpoint)

# Chuyển đổi sang đơn vị mong muốn (g/kg)
print(f"Specific Humidity: {specific_humidity.to('g/kg'):.4f}")
breakpoint()