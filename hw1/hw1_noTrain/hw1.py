import torch
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'

img1_input = Image.open("img1_input.png").convert("RGB")
img1_output = Image.open("img1_output.png").convert("RGB")
img2_input = Image.open("img2_input.png").convert("RGB")

transform = transforms.ToTensor()

img1_input_tensor = transform(img1_input).to(device, dtype=torch.float32)
img1_output_tensor = transform(img1_output).to(device, dtype=torch.float32)
img2_input_tensor = transform(img2_input).to(device, dtype=torch.float32)

def transform_rgb(img, dim=14):
    r = torch.flatten(img[0])
    g = torch.flatten(img[1])
    b = torch.flatten(img[2])
    rgb_list = [torch.ones_like(r), r, b, g, r * b, b * g, r * g, r ** 2, b ** 2, g ** 2, r ** 3, b ** 3, g ** 3, r * b * g]
    return torch.stack([rgb_list[i] for i in range(dim)])

print("="*30, "rfb_list = [torch.ones_like(r), r, b, g, r * b, b * g, r * g, r ** 2, b ** 2, g ** 2, r ** 3, b ** 3, g ** 3, r * b * g]", "="*30)

dim_list = [4, 7, 10, 14]
for idx, dim in enumerate(dim_list):
    X = transform_rgb(img1_input_tensor, dim).to(device)
    Y = torch.flatten(img1_output_tensor, start_dim=1).to(device)
    
    lam = 0.01
    I = torch.eye(dim, dtype=torch.float32, device=device)
    A = X @ X.T + lam * I
    B = X @ Y.T
    W = torch.linalg.solve(A, B)
    
    Y_pred = W.T @ X
    loss = ((W.T @ X - Y) ** 2).sum() + lam * (W ** 2).sum()
    
    print(f"dim = {dim}, loss = {loss.item():.6f}")

print("="*30, "rfb_list = [torch.ones_like(r), r ** 0.5, r, r ** 1.5, r ** 2, g ** 0.5, g, g ** 1.5, g ** 2, b ** 0.5, b, b ** 1.5, b ** 2]", "="*30)

def transform_rgb_best(img):
    r = torch.flatten(img[0])
    g = torch.flatten(img[1])
    b = torch.flatten(img[2])
    rgb_list = [torch.ones_like(r), r ** 0.5, r, r ** 1.5, r ** 2, g ** 0.5, g, g ** 1.5, g ** 2, b ** 0.5, b, b ** 1.5, b ** 2]
    return torch.stack([rgb for rgb in rgb_list])

X = transform_rgb_best(img1_input_tensor).to(device)
Y = torch.flatten(img1_output_tensor, start_dim=1).to(device)

lam = 0.01
I = torch.eye(X.size(0), dtype=torch.float32, device=device)
A = X @ X.T + lam * I
B = X @ Y.T
W = torch.linalg.solve(A, B)

Y_pred = W.T @ X
loss = ((W.T @ X - Y) ** 2).sum() + lam * (W ** 2).sum()

print(f"loss = {loss.item():.6f}")

img1_predicted_tensor = Y_pred.reshape_as(img1_input_tensor)
img2_predicted_tensor = (W.T @ transform_rgb_best(img2_input_tensor)).reshape_as(img2_input_tensor)

def transform_img(img_tensor):
    return (img_tensor.clamp(0, 1) * 255).round().to('cpu')

img1_predicted = transforms.ToPILImage()(transform_img(img1_predicted_tensor).to(torch.uint8))
img2_predicted = transforms.ToPILImage()(transform_img(img2_predicted_tensor).to(torch.uint8))
img1_predicted.save("img1_predicted.png")
img2_predicted.save("img2_predicted.png")

error = (transform_img(img1_output_tensor) - transform_img(img1_predicted_tensor)).abs().mean()
print(f"Error = {error:.6f}")