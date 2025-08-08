# Inference + Anomaly Scoring for Dashcam Autoencoder
# Extended for labeled anomalous testing data

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm
from model import Autoencoder


BASE_DIR = "/Users/pzhang/DashcamAnomaly"
FRAME_DIR = os.path.join(BASE_DIR, "training_data/frames")
MODEL_PATH = os.path.join(BASE_DIR, "models/autoencoder.pth")
OUTPUT_CSV = os.path.join(BASE_DIR, "anomaly_scores.csv")

TESTING_DIR = os.path.join(BASE_DIR, "testing_data", "testing")
ANNOTATION_DIR = os.path.join(BASE_DIR, "testing_data", "annotations")
OUTPUT_TEST_CSV = os.path.join(BASE_DIR, "test_anomaly_scores.csv")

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

# === Inference Function === #
def score_frames(frame_root, output_csv, annotations_root=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = FrameDataset(frame_root)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = Autoencoder()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    records = []
    criterion = nn.MSELoss(reduction='none')

    labels_lookup = {}
    if annotations_root:
        for f in os.listdir(annotations_root):
            if f.endswith(".npy"):
                labels_lookup[f.replace(".npy", "")] = np.load(os.path.join(annotations_root, f))

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Scoring frames from {frame_root}"):
            video_ids, paths, inputs = batch
            inputs = inputs.to(device)
            outputs = model(inputs)
            losses = criterion(outputs, inputs)
            per_image_loss = losses.view(losses.size(0), -1).mean(dim=1).cpu().numpy()

            for vid, path, score in zip(video_ids, paths, per_image_loss):
                label = None
                if annotations_root and vid in labels_lookup:
                    fname = os.path.basename(path)
                    idx = int(fname.replace("frame_", "").replace(".jpg", "")) // 1
                    if idx < len(labels_lookup[vid]):
                        label = int(labels_lookup[vid][idx])
                if annotations_root:
                    records.append((vid, path, score, label))
                else:
                    records.append((vid, path, score))

    df = pd.DataFrame(records, columns=["video_id", "frame_path", "anomaly_score", "label"] if annotations_root else ["video_id", "frame_path", "anomaly_score"])
    df.to_csv(output_csv, index=False)
    print(f"Saved scores to {output_csv}")

# === Entry Point === #
if __name__ == '__main__':
    # Score training/eval frames
    score_frames(FRAME_DIR, OUTPUT_CSV)
    # Score test frames with labels
    score_frames(TESTING_DIR, OUTPUT_TEST_CSV, annotations_root=ANNOTATION_DIR)
