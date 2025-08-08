# Inference + Anomaly Scoring for Dashcam Autoencoder
# Assumes model and frames exist

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm

BASE_DIR = "/Users/pzhang/DashcamAnomaly"
FRAME_DIR = os.path.join(BASE_DIR, "data/frames")
MODEL_PATH = os.path.join(BASE_DIR, "models/autoencoder.pth")
OUTPUT_CSV = os.path.join(BASE_DIR, "anomaly_scores.csv")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# === Dataset === #
class FrameDataset(Dataset):
    def __init__(self, frame_root):
        self.frame_paths = []
        for video_id in sorted(os.listdir(frame_root)):
            folder = os.path.join(frame_root, video_id)
            if os.path.isdir(folder):
                for f in sorted(os.listdir(folder)):
                    if f.endswith(".jpg"):
                        self.frame_paths.append((video_id, os.path.join(folder, f)))

        self.transform = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, idx):
        video_id, path = self.frame_paths[idx]
        img = Image.open(path).convert("L")
        return video_id, path, self.transform(img)

# === Model (same as training) === #
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

# === Inference === #
def inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FrameDataset(FRAME_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = Autoencoder().to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    records = []
    criterion = nn.MSELoss(reduction='none')

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Scoring frames"):
            video_ids, paths, inputs = batch
            inputs = inputs.to(device)
            outputs = model(inputs)
            losses = criterion(outputs, inputs)
            per_image_loss = losses.view(losses.size(0), -1).mean(dim=1).cpu().numpy()

            for vid, path, score in zip(video_ids, paths, per_image_loss):
                records.append((vid, path, score))

    df = pd.DataFrame(records, columns=["video_id", "frame_path", "anomaly_score"])
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved anomaly scores to {OUTPUT_CSV}")

if __name__ == '__main__':
    inference()
