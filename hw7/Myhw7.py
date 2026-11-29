from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 网络架构
class enhance_net_nopool(nn.Module):
    def __init__(self):
        super(enhance_net_nopool, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        
    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        x_r = F.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        
        x = x + r1 * (torch.pow(x, 2) - x)
        x = x + r2 * (torch.pow(x, 2) - x)
        x = x + r3 * (torch.pow(x, 2) - x)
        enhance_image_1 = x + r4 * (torch.pow(x, 2) - x)
        x = enhance_image_1 + r5 * (torch.pow(enhance_image_1, 2) - enhance_image_1)
        x = x + r6 * (torch.pow(x, 2) - x)
        x = x + r7 * (torch.pow(x, 2) - x)
        enhance_image = x + r8 * (torch.pow(x, 2) - x)
        r = torch.cat([r1, r2, r3, r4, r5, r6, r7, r8], 1)
        return enhance_image_1, enhance_image, r

# 图片处理函数
def enhance(model, photo, photo_name):
    image = photo.convert("RGB")
    original = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).to(device)
    
    with torch.inference_mode():
        _, enhanced, _ = model(x)
        
    result = enhanced[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
    Image.fromarray((result * 255).round().astype(np.uint8)).save(f"{photo_name}_enhanced.png")
    
model = enhance_net_nopool()
model.load_state_dict(torch.load("Epoch99.pth", map_location='cpu', weights_only=True))
model.to(device).eval()

photo1 = Image.open("photo1.jpg")
photo2 = Image.open("photo2.jpg")

enhance(model, photo1, "photo1")
enhance(model, photo2, "photo2")

# 求像素均值
def rgb_mean(photo_name):
    with Image.open(photo_name) as image:
        pixels = np.asarray(image.convert("RGB"))
        return pixels.mean() / 255.0
    
for name in ("photo1", "photo2"):
    before = rgb_mean(f"{name}.jpg")
    after = rgb_mean(f"{name}_enhanced.png")
    print(f"{name}: {before:.4f} -> {after:.4f}")