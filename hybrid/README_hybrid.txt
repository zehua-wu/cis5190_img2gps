Quick start

1) Train + build gallery + export submission-ready out/model.pt
   python train_hybrid_vit_knn.py --train_csv train.csv --img_root /ABS/PATH/TO/IMAGES --out_dir out

2) Submit these 3 files:
   - model.py
   - preprocess.py
   - out/model.pt  (rename to model.pt)

Notes:
- CSV columns (case-insensitive): image_path (or path/file/filepath/image), lat, lon, place_id(optional but recommended).
- Uses only numpy/pandas/torch/torchvision/opencv-python.
