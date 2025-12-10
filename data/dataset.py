

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pandas as pd

class GPSImageDataset(Dataset):
    def __init__(self, 
                 data_source,  # split DataFrame 
                 transform=None, 
                 stats=None,   # pre-computed statistics for normalization
                 root_dir=""   # directory path of images
                 ):
        
        self.root_dir = root_dir
        self.transform = transform
        
        # convert DataFrame to list of dicts for easier indexing
        if isinstance(data_source, pd.DataFrame):
            self.data_list = data_source.to_dict('records')
            self.df_access = data_source
        else:
            self.data_list = data_source
            self.df_access = pd.DataFrame(data_source)

        
        # statisitcs for normalization
        if stats:
            self.latitude_mean = stats['lat_mean']
            self.latitude_std = stats['lat_std']
            self.longitude_mean = stats['lon_mean']
            self.longitude_std = stats['lon_std']
        else:
            
            lat_col = 'latitude' if 'latitude' in self.df_access.columns else 'Latitude'
            lon_col = 'longitude' if 'longitude' in self.df_access.columns else 'Longitude'
            
            self.latitude_mean = self.df_access[lat_col].mean()
            self.latitude_std = self.df_access[lat_col].std()
            self.longitude_mean = self.df_access[lon_col].mean()
            self.longitude_std = self.df_access[lon_col].std()


    def __len__(self):
        return len(self.data_list)


    def __getitem__(self, idx):
        
        # Extract data dict by index
        example = self.data_list[idx] # provides img name and corresponding GPS values

        
        # get index-specified dict image's name key
        img_filename = example.get('file_name') or example.get('image') or example.get('filename')
        
        # concat as full path
        full_img_path = os.path.join(self.root_dir, img_filename)
        
        try:
            # open image by PIL
            image = Image.open(full_img_path).convert("RGB")
        except Exception as e:
            print(f"Error loading image: {full_img_path}")
            image = Image.new('RGB', (224, 224)) 

        # apply Transform 
        if self.transform:
            image = self.transform(image)


        lat_val = float(example.get('latitude') or example.get('Latitude'))
        lon_val = float(example.get('longitude') or example.get('Longitude'))

        # Normalize GPS coordinates
        lat_norm = (lat_val - self.latitude_mean) / (self.latitude_std + 1e-8)
        lon_norm = (lon_val - self.longitude_mean) / (self.longitude_std + 1e-8)
        
        gps_coords = torch.tensor([lat_norm, lon_norm], dtype=torch.float32)

        return image, gps_coords