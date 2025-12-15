# prepare_data(csv_path) -> (X, y)
# y must be raw [lat, lon] degrees.

import os
import pandas as pd

_IMG_COLS = ["image_path", "path", "file", "filepath", "image", "file_name"]
_LAT_COLS = ["lat", "latitude"]
_LON_COLS = ["lon", "longitude"]

def _pick_col(df, candidates):
    cols = {c.lower(): c for c in df.columns}
    for k in candidates:
        kk = k.lower()
        if kk in cols:
            return cols[kk]
    raise KeyError(f"Missing column. Need one of: {candidates}. Have: {list(df.columns)}")

def prepare_data(csv_path: str):
    df = pd.read_csv(csv_path)
    c_img = _pick_col(df, _IMG_COLS)
    c_lat = _pick_col(df, _LAT_COLS)
    c_lon = _pick_col(df, _LON_COLS)

    base = os.path.dirname(os.path.abspath(csv_path))

    X, y = [], []
    for _, row in df.iterrows():
        p = str(row[c_img])
        if not os.path.isabs(p):
            p = os.path.join(base, p)
        X.append(p)
        y.append([float(row[c_lat]), float(row[c_lon])])
    return X, y
