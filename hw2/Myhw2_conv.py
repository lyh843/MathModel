import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
from pathlib import Path

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)

# 训练数据加载
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=256, shuffle=True)

# 模型架构
class MyVAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),                       # [B, 32, 14, 14]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),                       # [B, 64, 7, 7]
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.fc_mean = nn.Linear(128, 2)
        self.fc_lvar = nn.Linear(128, 2)

        self.decoder = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),

            nn.Upsample(size=(14, 14), mode="bilinear",
                        align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(size=(28, 28), mode="bilinear",
                        align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )

    def encode(self, input):
        hidden = self.encoder(input)
        return self.fc_mean(hidden), self.fc_lvar(hidden)

    def reparameterize(self, mean, lvar):
        return mean + torch.exp(0.5 * lvar) * torch.randn_like(mean)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        return self.decode(z), mean, lvar

# 模型训练
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
model = MyVAE().to(device)
loss_fn = nn.L1Loss(reduction='none')
optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)

for epoch in range(100):
    model.train()
    epoch_loss = 0.0
    
    for images, _ in train_dataloader:
        images = images.to(device)
        targets = images.reshape(images.size(0), -1)
        result, mu, log_var = model(images)
        
        recon_loss = loss_fn(torch.flatten(result, start_dim=1), targets).sum(dim=1).mean()
        kl_loss = 0.5 * (torch.exp(log_var) + torch.square(mu) - 1 - log_var).sum(dim=1).mean()
        loss = recon_loss + kl_loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * images.size(0)
        
    if (epoch + 1) % 10 == 0.0:
        print(f"Epoch {epoch + 1}: loss = {epoch_loss / len(train_data):.4f}")
        

# 生成 [-3, 3] * [-3, 3] 隐空间范围上的图像
model.eval()
axis = torch.linspace(-3, 3, 21, device=device)
y, x = torch.meshgrid(axis.flip(0), axis, indexing='ij')
z = torch.stack((x, y), dim=-1).reshape(-1, 2)

with torch.no_grad():
    images = model.decode(z).reshape(21, 21, 28, 28)
    canvas = images.permute(0, 2, 1, 3).reshape(21 * 28, 21 * 28)
    
grid_image = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
grid_image.save(output_dir / "latent_grid.png")

# 根据第一个数字 5, 加入 10 个随机噪声，来生成图像
first_five_index = (train_data.targets == 5).nonzero(as_tuple=True)[0][0].item()
input_image, _ = train_data[first_five_index]

torch.manual_seed(42)

model.eval()
with torch.no_grad():
    mu, log_var = model.encode(input_image.unsqueeze(0).to(device))
    z_samples = model.reparameterize(mu.expand(10, -1), log_var.expand(10, -1))
    outputs = model.decode(z_samples).reshape(2, 5, 28, 28)
    canvas = outputs.permute(0, 2, 1, 3).reshape(2 * 28, 5 * 28)
    
original = Image.fromarray(input_image.squeeze(0).mul(255).byte().numpy())
generated = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
original.save(output_dir / "input_five.png")
generated.save(output_dir / "five_samples.png")