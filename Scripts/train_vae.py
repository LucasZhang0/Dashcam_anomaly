import os
import torch
from torchvision import transforms
from tqdm import tqdm
from frame_dataset import FrameDataset
from SceneConditionedVAE import SceneConditionedVAE
import torch.nn.functional as F

FRAME_SIZE = (128, 128)
MODEL_DIR = "/Users/pzhang/DashcamAnomaly/Models"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_vae():
    csv_file = "/Users/pzhang/DashcamAnomaly/Scripts/new_scene_labels.csv"
    label_to_idx = get_label_to_idx(csv_file)
    print(f"Detected {len(label_to_idx)} scene classes.")

    dataset = FrameDataset(csv_file, label_to_idx,
        transform=transforms.Compose([
            transforms.Resize(FRAME_SIZE),
            transforms.ToTensor()
        ])
    )

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    model = SceneConditionedVAE(num_scenes=len(label_to_idx)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(10):
        model.train()
        total_loss = 0
        for imgs, labels in tqdm(dataloader):
            imgs, labels = imgs.to(device), labels.to(device)
            recon, mu, logvar = model(imgs, labels)
            loss = vae_loss(recon, imgs, mu, logvar)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"[Epoch {epoch}] Loss: {total_loss / len(dataloader):.4f}")

    torch.save(model.state_dict(), os.path.join(MODEL_DIR, "scene_vae.pth"))
import csv

def get_label_to_idx(csv_file):
    label_set = set()
    with open(csv_file, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            _, _, label = row
            label_set.add(label.strip())
    label_list = sorted(list(label_set))
    return {label: idx for idx, label in enumerate(label_list)}

def vae_loss(recon_x, x, mu, logvar):
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    # KL divergence
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss

train_vae()