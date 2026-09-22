import torch
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'

img1_input = Image.open("img1_input.png").convert("RGB")
img1_output = Image.open("img1_output.png").convert("RGB")
img2_input = Image.open("img2_input.png").convert("RGB")

transform = transforms.ToTensor()

img1_input_tensor = transform(img1_input).to(device=device)
img1_output_tensor = transform(img1_output).to(device=device)
img2_input_tensor = transform(img2_input).to(device=device)

def transform_rgb(img):
    img_r = torch.flatten(img[0])
    img_g = torch.flatten(img[1])
    img_b = torch.flatten(img[2])
    return torch.stack([torch.ones_like(img_r), img_r, img_g, img_b, img_r * img_g, img_r * img_b, img_g * img_b, img_r ** 2, img_g ** 2, img_b ** 2, img_r ** 3, img_g ** 3, img_b ** 3, img_r * img_g * img_b])

X = transform_rgb(img1_input_tensor).to(device=device)
print(X.shape)

torch.manual_seed(42)
W = torch.randn(14, 3, dtype=torch.float32, device=device, requires_grad=True)
lam = 0.01
epochs = 30000
optimizer = torch.optim.Adam([W], lr=0.01)
schedule = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10000,
    gamma=0.5
)
y_true = torch.flatten(img1_output_tensor, start_dim=1).to(device=device)

generator = torch.Generator().manual_seed(42)
indices = torch.randperm(X.shape[1], generator=generator).to(X.device)
n_train = int(X.shape[1] * 0.8)

train_idx = indices[:n_train]
val_idx = indices[n_train:]

X_train, y_train = X[:, train_idx], y_true[:, train_idx]
X_val, y_val = X[:, val_idx], y_true[:, val_idx]

for epoch in range(epochs):
    optimizer.zero_grad()
    y_pred = W.T @ X_train
    
    data_loss = torch.sum((y_pred - y_train) ** 2)
    struct_loss = torch.sum(W ** 2)
    loss = data_loss + lam * struct_loss
    loss.backward()
    
    optimizer.step()
    schedule.step()
    
    if (epoch + 1) % 3000 == 0:
        with torch.no_grad():
            val_data_loss = torch.sum((W.T @ X_val - y_val) ** 2)
            print(f"epoch={epoch + 1}, loss = {loss.item():.6f}, data_loss = {data_loss.item():.6f}, struct_loss = {struct_loss.item():.6f}, val_data_loss = {val_data_loss.item():.6f}")
        
error = torch.abs(W.T @ X - torch.flatten(img1_output_tensor, start_dim=1)).mean() * 255
print(f"Error = {error:.6f}")

img1_input_tensor_transform, img2_input_tensor_transform = transform_rgb(img1_input_tensor), transform_rgb(img2_input_tensor)
img1_output, img2_output = W.T @ img1_input_tensor_transform, W.T @ img2_input_tensor_transform
img1_output, img2_output = img1_output.reshape_as(img1_input_tensor), img2_output.reshape_as(img2_input_tensor)
img1_output, img2_output = img1_output.clamp(0, 1), img2_output.clamp(0, 1)
img1_output, img2_output = transforms.ToPILImage()(img1_output), transforms.ToPILImage()(img2_output)
img1_output.save("img1_predicted.png")
img2_output.save("img2_predicted.png")