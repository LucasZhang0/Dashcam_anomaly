import os
import torch
from torchvision import transforms
from tqdm import tqdm
from frame_dataset import FrameDataset  # Make sure this can return only images
from Unconditioned_vae import UnconditionalVAE  # Updated model name
import torch.nn.functional as F

FRAME_SIZE = (128, 128)
MODEL_DIR = "/Users/pzhang/DashcamAnomaly/Models"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train_vae():
    csv_file = "/Users/pzhang/DashcamAnomaly/Scripts/new_scene_labels.csv"

    # Dataset (assumes FrameDataset can optionally ignore labels)
    dataset = FrameDataset(csv_file,
        transform=transforms.Compose([
            transforms.Resize(FRAME_SIZE),
            transforms.ToTensor()
        ])
    )

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model = UnconditionalVAE(latent_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        model.train()
        total_loss = 0
        for imgs in tqdm(dataloader):
            imgs = imgs.to(device)
            recon, mu, logvar = model(imgs)
            loss = vae_loss(recon, imgs, mu, logvar)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[Epoch {epoch}] Loss: {total_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "uncond_vae.pth"))

def vae_loss(recon_x, x, mu, logvar):
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss

train_vae()
