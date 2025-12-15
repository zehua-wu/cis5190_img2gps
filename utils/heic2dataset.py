import os
import csv
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS
import pillow_heif


pillow_heif.register_heif_opener()

def get_decimal_from_dms(dms, ref):
    
    degrees = dms[0]
    minutes = dms[1]
    seconds = dms[2]
    
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    
    if ref in ['S', 'W']:
        decimal = -decimal
        
    return decimal

def get_gps_info(image):
    
    try:
        exif = image.getexif()
        
        gps_ifd = exif.get_ifd(0x8825)
        
        if not gps_ifd:
            return None, None

        gps_info = {GPSTAGS.get(key, key): value for key, value in gps_ifd.items()}

        
        if 'GPSLatitude' in gps_info and 'GPSLatitudeRef' in gps_info and \
           'GPSLongitude' in gps_info and 'GPSLongitudeRef' in gps_info:
            
            lat = get_decimal_from_dms(gps_info['GPSLatitude'], gps_info['GPSLatitudeRef'])
            lon = get_decimal_from_dms(gps_info['GPSLongitude'], gps_info['GPSLongitudeRef'])
            return lat, lon
            
    except Exception as e:
        print(f"GPS 读取错误: {e}")
        
    return None, None

def process_dataset(source_folder, output_root):
    
    # images -> data/zh_images 下
    # CSV -> data/zh_metadata.csv
    images_out_dir = os.path.join(output_root, "images")
    csv_path = os.path.join(output_root, "gt_gps_coords.csv")
    
    if not os.path.exists(images_out_dir):
        os.makedirs(images_out_dir)
        print(f"create directory: {images_out_dir}")

    
    files = [f for f in os.listdir(source_folder) if f.lower().endswith('.heic')]
    files.sort()

    success_count = 0
    skip_count = 0

    print(f"find {len(files)}  HEIC files\n")

    # --- write into CSV  ---
    with open(csv_path, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "latitude", "longitude"])

        for filename in files:
            src_path = os.path.join(source_folder, filename)
            
            try:
                
                img = Image.open(src_path)
                
                
                lat, lon = get_gps_info(img)
                
                if lat is None or lon is None:
                    print(f"No GPS info, skip: {filename}")
                    skip_count += 1
                    continue

                
                new_filename = os.path.splitext(filename)[0] + ".jpg"
                dst_path = os.path.join(images_out_dir, new_filename)
                
                img = img.convert("RGB")
                img.save(dst_path, "JPEG", quality=95)

                
                writer.writerow([f"{new_filename}", lat, lon])
                
                success_count += 1
                

            except Exception as e:
                print(f"process {filename} failed: {e}")
                skip_count += 1

    
    print(f"Dataset location: {output_root}")
    print(f"Metadata location: {csv_path}")


INPUT_FOLDER = "/home/ubuntu/projects/data/newpic" 

OUTPUT_DATASET_FOLDER = "/home/ubuntu/projects/data/img_dataset"


if __name__ == "__main__":
    if os.path.exists(INPUT_FOLDER):
        process_dataset(INPUT_FOLDER, OUTPUT_DATASET_FOLDER)
    else:
        print(f"cannot find directory '{INPUT_FOLDER}'")