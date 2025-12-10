from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import pillow_heif

# 1. 注册 HEIC opener，让 PIL 能识别 HEIC
pillow_heif.register_heif_opener()

def get_decimal_from_dms(dms, ref):
    """
    辅助函数：将度分秒 (DMS) 转换成十进制
    """
    degrees = dms[0]
    minutes = dms[1]
    seconds = dms[2]
    
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    
    if ref in ['S', 'W']:
        decimal = -decimal
        
    return decimal

def get_image_gps(image_path):
    try:
        image = Image.open(image_path)
        
        # --- 核心修改开始 ---
        # 不使用 _getexif()，改用标准 getexif()
        exif = image.getexif()
        
        # GPS 信息通常存储在 IFD 0x8825 (34853) 中
        # get_ifd 是 Pillow 8.2+ 的功能
        gps_ifd = exif.get_ifd(0x8825)
        
        if not gps_ifd:
            return "该图片不包含 GPS 信息 (或读取失败)"
            
        # 将数字 Key 转换为可读的字符串 Key (例如 1 -> 'GPSLatitudeRef')
        gps_info = {GPSTAGS.get(key, key): value for key, value in gps_ifd.items()}
        # --- 核心修改结束 ---

        # 提取经纬度和参考方向
        lat_data = gps_info.get('GPSLatitude')
        lat_ref = gps_info.get('GPSLatitudeRef')
        lon_data = gps_info.get('GPSLongitude')
        lon_ref = gps_info.get('GPSLongitudeRef')

        if lat_data and lat_ref and lon_data and lon_ref:
            latitude = get_decimal_from_dms(lat_data, lat_ref)
            longitude = get_decimal_from_dms(lon_data, lon_ref)
            
            return {
                "filename": image_path.split('/')[-1],
                "latitude": latitude,
                "longitude": longitude,
                "maps_link": f"https://www.google.com/maps?q={latitude},{longitude}"
            }
        else:
            return "GPS 数据不完整"

    except Exception as e:
        return f"处理出错: {e}"

# --- 测试运行 ---
image_file = "./data/IMG_6989.HEIC"  # 确保路径正确

print(f"--- 正在分析: {image_file} ---")
result = get_image_gps(image_file)

if isinstance(result, dict):
    print(f"纬度 (Latitude): {result['latitude']}")
    print(f"经度 (Longitude): {result['longitude']}")
    print(f"Google Map: {result['maps_link']}")
else:
    print(result)