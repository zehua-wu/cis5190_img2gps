import os
import csv
from PIL import Image
from PIL.ExifTags import GPSTAGS
import pillow_heif

pillow_heif.register_heif_opener()


def _to_float(x):
    """EXIF rational / tuple -> float"""
    try:
        return float(x)
    except TypeError:
        # e.g. (num, den)
        return float(x[0]) / float(x[1])


def get_decimal_from_dms(dms, ref):
    degrees = _to_float(dms[0])
    minutes = _to_float(dms[1])
    seconds = _to_float(dms[2])

    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ["S", "W"]:
        decimal = -decimal
    return decimal


def get_gps_info(image):
    try:
        exif = image.getexif()
        gps_ifd = exif.get_ifd(0x8825)  # GPS IFD
        if not gps_ifd:
            return None, None

        gps_info = {GPSTAGS.get(k, k): v for k, v in gps_ifd.items()}

        if ("GPSLatitude" in gps_info and "GPSLatitudeRef" in gps_info and
            "GPSLongitude" in gps_info and "GPSLongitudeRef" in gps_info):
            lat = get_decimal_from_dms(gps_info["GPSLatitude"], gps_info["GPSLatitudeRef"])
            lon = get_decimal_from_dms(gps_info["GPSLongitude"], gps_info["GPSLongitudeRef"])
            return lat, lon
    except Exception as e:
        print(f"GPS 读取错误: {e}")

    return None, None


def collect_heic_files(input_folders):
    """Return list of (source_folder, filename, full_path)"""
    all_items = []
    for folder in input_folders:
        if not os.path.exists(folder):
            print(f"[WARN] skip missing folder: {folder}")
            continue
        for fn in os.listdir(folder):
            if fn.lower().endswith(".heic"):
                all_items.append((folder, fn, os.path.join(folder, fn)))
    all_items.sort(key=lambda x: (x[0], x[1]))
    return all_items


def process_multiple_folders(input_folders, output_root):
    images_out_dir = os.path.join(output_root, "images")
    csv_path = os.path.join(output_root, "gt_gps_coords.csv")
    os.makedirs(images_out_dir, exist_ok=True)

    items = collect_heic_files(input_folders)
    print(f"Total HEIC files found: {len(items)}")

    success_count = 0
    skip_count = 0
    name_collision = 0

    used_names = set()

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # 加一列 source，方便回溯
        writer.writerow(["file_name", "latitude", "longitude"])

        for i, (src_folder, filename, src_path) in enumerate(items, 1):
            try:
                img = Image.open(src_path)

                lat, lon = get_gps_info(img)
                if lat is None or lon is None:
                    skip_count += 1
                    continue

                
                folder_tag = os.path.basename(os.path.normpath(src_folder))
                base = os.path.splitext(filename)[0]
                out_name = f"{folder_tag}__{base}.jpg"

                # 万一还是撞名（极少见），加递增后缀
                if out_name in used_names:
                    name_collision += 1
                    k = 2
                    while True:
                        out_name2 = f"{folder_tag}__{base}__{k}.jpg"
                        if out_name2 not in used_names:
                            out_name = out_name2
                            break
                        k += 1

                used_names.add(out_name)
                dst_path = os.path.join(images_out_dir, out_name)

                img = img.convert("RGB")
                img.save(dst_path, "JPEG", quality=95)

                writer.writerow([out_name, lat, lon, src_folder, filename])
                success_count += 1

                if i % 25 == 0:
                    print(f"[{i}/{len(items)}] success={success_count}, skip={skip_count}")

            except Exception as e:
                print(f"process failed: {src_path} | err={e}")
                skip_count += 1

        
        f.flush()
        os.fsync(f.fileno())

    print(f"\nDone. Output dataset: {output_root}")
    print(f"Images saved to: {images_out_dir}")
    print(f"CSV saved to: {csv_path}")
    print(f"success={success_count}, skip={skip_count}, collisions_fixed={name_collision}")


if __name__ == "__main__":
    INPUT_FOLDERS = [
        "/home/ubuntu/projects/data/newpic",
        "/home/ubuntu/projects/data/newpic2",
        "/home/ubuntu/projects/data/newpic3", 
        "/home/ubuntu/projects/cis5190_img2gps/data/zh_img_raw"
    ]
    OUTPUT_DATASET_FOLDER = "/home/ubuntu/projects/data/img_dataset"
    process_multiple_folders(INPUT_FOLDERS, OUTPUT_DATASET_FOLDER)
