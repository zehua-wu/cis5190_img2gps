import os
from pathlib import Path
import pandas as pd

from PIL import Image
import pillow_heif


# ====== 你需要改这几个路径 ======
CSV_IN  = "/home/ubuntu/projects/data/img_dataset/gt_gps_coords.csv"
OUT_IMG_DIR = "/home/ubuntu/projects/data/img_dataset/images_reindexed"  # 输出新图片目录
CSV_OUT = "/home/ubuntu/projects/data/img_dataset/gt_gps_coords_reindexed.csv"
# =================================

PAD = 3  # 812 -> 3位够用: 000~811


def _read_flexible_csv(path: Path) -> pd.DataFrame:
    """
    你的CSV header 可能只有3列，但每行实际有5列。
    这里强制按5列读：file_name, latitude, longitude, source_folder, source_file
    """
    # 先读第一行看看有无header
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()

    has_header = ("file_name" in first.lower()) and ("latitude" in first.lower())

    if has_header:
        df = pd.read_csv(path, header=0)
        # 如果只有3列，但实际每行5列，pandas会把多余的塞进同一列里，必须重读
        if df.shape[1] < 5:
            df = pd.read_csv(
                path,
                header=0,
                names=["file_name", "latitude", "longitude", "source_folder", "source_file"],
                engine="python",
            )
    else:
        df = pd.read_csv(
            path,
            header=None,
            names=["file_name", "latitude", "longitude", "source_folder", "source_file"],
            engine="python",
        )
    return df


def _ensure_jpg(src_path: Path, dst_path: Path):
    """
    把 src_path 转成 jpg 写到 dst_path（dst_path 以 .jpg 结尾）
    支持 heic/jpg/png 等。
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    suf = src_path.suffix.lower()
    if suf in [".jpg", ".jpeg"]:
        # 直接转存/复制（为了统一尺寸/模式，还是走 PIL 保存一遍更稳）
        im = Image.open(src_path).convert("RGB")
        im.save(dst_path, format="JPEG", quality=95)
        return

    if suf == ".heic":
        heif = pillow_heif.read_heif(str(src_path))
        im = Image.frombytes(
            heif.mode, heif.size, heif.data,
            "raw", heif.mode, heif.stride
        ).convert("RGB")
        im.save(dst_path, format="JPEG", quality=95)
        return

    # 其它格式：png/webp/...
    im = Image.open(src_path).convert("RGB")
    im.save(dst_path, format="JPEG", quality=95)


def main():
    csv_in = Path(CSV_IN)
    out_img_dir = Path(OUT_IMG_DIR)
    csv_out = Path(CSV_OUT)

    df = _read_flexible_csv(csv_in)
    print("Rows in CSV:", len(df))
    print("CSV columns:", list(df.columns))

    # 基本检查
    need = {"file_name", "latitude", "longitude"}
    if not need.issubset(set(df.columns)):
        raise ValueError(f"CSV must contain {need}, got {set(df.columns)}")

    # 如果 source_folder/source_file 不存在，就只能用 file_name 去找
    has_source = ("source_folder" in df.columns) and ("source_file" in df.columns)

    missing = []
    new_names = []

    for i, row in df.iterrows():
        new_name = f"img_{i:0{PAD}d}.jpg"
        new_names.append(new_name)

        # 决定原图路径
        if has_source and pd.notna(row.get("source_folder")) and pd.notna(row.get("source_file")):
            src = Path(str(row["source_folder"])) / str(row["source_file"])
        else:
            # fallback: 假设 file_name 本身就在同一个目录（或你自己改成别的 root）
            src = Path(str(row["file_name"]))

        if not src.is_absolute():
            # 如果你想把相对路径解释为 “相对于 CSV 所在目录”
            src = (csv_in.parent / src).resolve()

        if not src.exists():
            missing.append(str(src))
            continue

        dst = out_img_dir / new_name
        _ensure_jpg(src, dst)

    if missing:
        print("[ERROR] Missing source images (show first 20):")
        for p in missing[:20]:
            print(" ", p)
        print(f" ... total missing: {len(missing)}")
        raise SystemExit(1)

    # 写新CSV：只保留三列（并且 file_name 用新名字）
    out_df = pd.DataFrame({
        "file_name": new_names,
        "latitude": df["latitude"].astype(float),
        "longitude": df["longitude"].astype(float),
    })
    out_df.to_csv(csv_out, index=False)

    print("Done!")
    print("Wrote images to:", out_img_dir)
    print("Wrote new CSV to:", csv_out)


if __name__ == "__main__":
    main()
