import os

# rename file as index-based .heic files

def batch_rename_heic(folder_path):
    
    files = [f for f in os.listdir(folder_path) if f.lower().endswith('.heic')]
    
    
    files.sort()
    
    total = len(files)

    
    for index, filename in enumerate(files):
        
        old_path = os.path.join(folder_path, filename)
        
        new_filename = f"img_{index}.heic"
        new_path = os.path.join(folder_path, new_filename)
        
        if old_path == new_path:
            continue
            
        
        try:
            
            if os.path.exists(new_path):
                continue
                
            os.rename(old_path, new_path)
            
        except Exception as e:
            print(f"unable to rename {filename}: {e}")

    print(f"total {total} files")

target_folder = "./data/zh_img_raw" 


if os.path.exists(target_folder):
    batch_rename_heic(target_folder)
else:
    print(f"cannot find folder: {target_folder}")