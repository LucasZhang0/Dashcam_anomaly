# Autoencoder Training Script for Dashcam Frames
# Assumes frames are extracted to: /Users/pzhang/DashcamAnomaly/frames/{video_id}/frame_XXXXX.jpg

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm import tqdm

BASE_DIR = "/Users/pzhang/DashcamAnomaly"
FRAME_DIR = os.path.join(BASE_DIR, "data/frames")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models/autoencoder.pth")

IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3

# === Dataset === #
class DashcamFrameDataset(Dataset):
    def __init__(self, frame_root):
        self.frame_paths = []
        for video_folder in sorted(os.listdir(frame_root)):
            folder_path = os.path.join(frame_root, video_folder)
            if os.path.isdir(folder_path):
                for f in sorted(os.listdir(folder_path)):
                    if f.endswith(".jpg"):
                        self.frame_paths.append(os.path.join(folder_path, f))

        self.transform = transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # Assuming grayscale
        ])

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, idx):
        img = Image.open(self.frame_paths[idx]).convert("L")  # Grayscale
        return self.transform(img)

# === Model === #
class Autoencoder(nn.Module):
    def __init__(self):
        super(Autoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # -> 64x64
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),  # -> 32x32
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),  # -> 16x16
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),  # -> 8x8
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),  # -> 16x16
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),  # -> 32x32
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),  # -> 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),  # -> 128x128
            nn.Tanh()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

# === Training === #
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = DashcamFrameDataset(FRAME_DIR)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = Autoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, inputs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

if __name__ == '__main__':
    train()
