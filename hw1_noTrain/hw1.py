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

dim_list = [4, 7, 10, 14]
W_list = []
X_list = []
dim_loss = []
best_loss = float('inf')
best_dim_idx = 0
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

    dim_loss.append(loss)
    W_list.append(W)
    X_list.append(X)
    
    print(f"dim = {dim}, loss = {loss.item()}")
    
    if loss.item() < best_loss:
        best_loss = loss.item()
        best_dim_idx = idx

print(f"best_dim = {dim_list[best_dim_idx]}, best_loss = {best_loss}")

Y_best_pred = W_list[best_dim_idx].T @ X_list[best_dim_idx]
img1_predicted_tensor = Y_best_pred.reshape_as(img1_input_tensor)
img2_predicted_tensor = (W_list[best_dim_idx].T @ transform_rgb(img2_input_tensor, dim_list[best_dim_idx])).reshape_as(img2_input_tensor)

def transform_img(img_tensor):
    return (img_tensor.clamp(0, 1) * 255).round().to('cpu')

img1_predicted = transforms.ToPILImage()(transform_img(img1_predicted_tensor).to(torch.uint8))
img2_predicted = transforms.ToPILImage()(transform_img(img2_predicted_tensor).to(torch.uint8))
img1_predicted.save("img1_predicted.png")
img2_predicted.save("img2_predicted.png")

error = (transform_img(img1_output_tensor) - transform_img(img1_predicted_tensor)).abs().mean()
print(f"Error = {error}")