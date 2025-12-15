from PIL import Image
import torch
from submission.processing import processor
from models.vit_model import CustomViTRegressor

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CustomViTRegressor(num_outputs=2).to(device)
model.load_state_dict(torch.load("best_vit_gps.pth", map_location=device))
model.eval()

img = Image.open("data/zh_images/img_87.jpg")  
pred = processor.predict(model, img, device=device)
print(pred)
