import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from PIL import Image
from IPython.display import display

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(42))
output_dir = Path('vaegen_outputs')
output_dir.mkdir(exist_ok=True)

def make_train_dataloader(seed=42):
    return DataLoader(train_data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))

# 全连接VAE
class MyLinearVAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        
        self.fc_mean = nn.Linear(64, 2)
        self.fc_lvar = nn.Linear(64, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28)
        )
        
    def encode(self, input):
        input = input.flatten(start_dim=1)
        x = self.encoder(input)
        mean = self.fc_mean(x)
        lvar = self.fc_lvar(x)
        return mean, lvar
    
    def reparameterize(self, mean, lvar):
        eps = torch.randn_like(mean)
        std = torch.exp(0.5 * lvar)
        return mean + std * eps
    
    def decode(self, input):
        x = self.decoder(input)
        return x.reshape(-1, 1, 28, 28)
    
    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        output = self.decode(z)
        return output, mean, lvar

# 卷积VAE
class MyConvVAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU()
        )
        
        self.fc_mean = nn.Linear(128, 2)
        self.fc_lvar = nn.Linear(128, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )
        
    def encode(self, input):
        x = self.encoder(input)
        mean = self.fc_mean(x)
        lvar = self.fc_lvar(x)
        return mean, lvar
    
    def reparameterize(self, mean, lvar):
        eps = torch.randn_like(mean)
        std = torch.exp(0.5 * lvar)
        return mean + eps * std
    
    def decode(self, input):
        return self.decoder(input)
    
    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        output = self.decode(z)
        return output, mean, lvar

# 判别器
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 32, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(32, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            spectral_norm(nn.Linear(64 * 7 * 7, 1))
        )
        
    def forward(self, images):
        return self.net(images).flatten()

linearModel = MyLinearVAE().to(device)
convModel = MyConvVAE().to(device)
linearDiscriminator = Discriminator().to(device)
convDiscriminator = Discriminator().to(device)

# VAE训练函数
def train_vae(model, dataloader, device, epochs=100, lr=4e-4):
    loss_fn = nn.L1Loss(reduction='none')
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        totals = torch.zeros(3, device=device)
        sample_count = 0
        
        for images, _ in dataloader:
            images = images.to(device)
            targets = images.reshape(images.size(0), -1)
            result, mu, lvar = model(images)
            
            recon_loss = loss_fn(torch.flatten(result, start_dim=1), targets).sum(dim=1).mean()
            kl_loss = 0.5 * (torch.exp(lvar) + torch.square(mu) - 1 - lvar).sum(dim=1).mean()
            loss = recon_loss + kl_loss
            
            optim.zero_grad()
            loss.backward()
            optim.step()
            
            totals += torch.stack((loss, recon_loss, kl_loss)).detach() * len(images)
            sample_count += len(images)
            
        loss, l1, kl = (totals / sample_count).tolist()
        history.append(dict(epoch=epoch + 1, loss=loss, l1=l1, kl=kl))
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}: loss = {loss:.4f}")
    return history

# 对抗器训练
def train_gan(model, discriminator, dataloader, device, epochs=40, lr_g=1e-4, lr_d=1e-4):
    optim_g = torch.optim.Adam(model.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optim_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    history = []

    for epoch in range(epochs):
        model.train()
        totals = torch.zeros(5, device=device)
        sample_count = 0
        for images, _ in dataloader:
            images = images.to(device)
            reconstructed, mu, lvar = model(images)
            prior_images = model.decode(torch.randn(len(images), 2, device=device))
            fake_q, fake_p = reconstructed.clamp(0, 1), prior_images.clamp(0, 1)
            
            discriminator.requires_grad_(True).train()
            optim_d.zero_grad()
            d_loss = (0.5 * (discriminator(images) - 1).square().mean()
                      + 0.25 * discriminator(fake_q.detach()).square().mean()
                      + 0.25 * discriminator(fake_p.detach()).square().mean())
            d_loss.backward()
            optim_d.step()
            
            discriminator.requires_grad_(False).eval()
            optim_g.zero_grad()
            l1 = (reconstructed - images).abs().flatten(1).sum(1).mean()
            kl = 0.5 * (torch.exp(lvar) + torch.square(mu) - 1 - lvar).sum(1).mean()
            adv = (0.25 * (discriminator(fake_q) - 1).square().mean()
                   + 0.25 * (discriminator(fake_p) - 1).square().mean())
            g_loss = l1 + kl + adv
            g_loss.backward()
            optim_g.step()
            totals += torch.stack((g_loss, l1, kl, adv, d_loss)).detach() * len(images)
            sample_count += len(images)
            
        g, l1, kl, adv, d = (totals / sample_count).tolist()
        history.append(dict(epoch=epoch + 1, g_loss=g, l1=l1, kl=kl, adv=adv, d_loss=d))
        print(f'Epoch {epoch + 1:02d}: G={g:.4f}, L1={l1:.4f}, KL={kl:.4f}, adv={adv:.4f}, D={d:.4f}')
    return history

# 结果展示函数
@torch.no_grad()
def show_results(model, prefix):
    was_training = model.training
    model.eval()
    axis = torch.linspace(-3, 3, 21, device=device)
    y, x = torch.meshgrid(axis.flip(0), axis, indexing='ij')
    z = torch.stack((x, y), dim=-1).reshape(-1, 2)
    images = model.decode(z).reshape(21, 21, 28, 28)
    canvas = images.permute(0, 2, 1, 3).reshape(21 * 28, 21 * 28)
    grid_image = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
    grid_image.save(output_dir / f"{prefix}_grid.png")

    first_five_index = (train_data.targets == 5).nonzero(as_tuple=True)[0][0].item()
    input_image, _ = train_data[first_five_index]
    mu, lvar = model.encode(input_image.unsqueeze(0).to(device))
    eps = torch.randn(10, 2, generator=torch.Generator().manual_seed(42)).to(device)
    z_samples = mu + torch.exp(0.5 * lvar) * eps
    outputs = model.decode(z_samples).reshape(2, 5, 28, 28)
    canvas = outputs.permute(0, 2, 1, 3).reshape(2 * 28, 5 * 28)
    
    original = Image.fromarray(input_image.squeeze(0).mul(255).byte().numpy())
    generated = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
    original.save(output_dir / 'input_five.png')
    generated.save(output_dir / f"{prefix}_five.png")
    print(prefix)
    display(grid_image)
    display(original.resize((112, 112), Image.Resampling.NEAREST))
    display(generated.resize((560, 224), Image.Resampling.NEAREST))
    model.train(was_training)

# 线性VAE训练
linear_vae_history = train_vae(linearModel, make_train_dataloader(), device)
show_results(linearModel, 'linear_before_gan')

# 线性对抗VAE
linear_gan_history = train_gan(linearModel, linearDiscriminator, make_train_dataloader(), device)
show_results(linearModel, 'linear_after_gan')

# 卷积VAE
conv_vae_history = train_vae(convModel, make_train_dataloader(), device)
show_results(convModel, 'conv_before_gan')

# 卷积对抗VAE
conv_gan_history = train_gan(convModel, convDiscriminator, make_train_dataloader(), device)
show_results(convModel, 'conv_after_gan')