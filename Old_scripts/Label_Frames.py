# Project: Dashcam Anomaly Detection with Scene Labels
# Main directory assumed: /Users/pzhang/DashcamAnomaly/

import os
import cv2
import torch
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet18
import numpy as np
from tqdm import tqdm

# === CONFIG === #
BASE_DIR = "/Users/pzhang/DashcamAnomaly"
VIDEO_DIR = os.path.join(BASE_DIR, "Training_data/videos")
FRAME_DIR = os.path.join(BASE_DIR, "Training_data/frames")
MODEL_DIR = os.path.join(BASE_DIR, "models") 
SCENE_LABEL_FILE = os.path.join(BASE_DIR, "Scripts/new_scene_labels.csv")
FRAME_SIZE = (128, 128)
FRAME_STEP = 30  # Sample every 30 frames (~1s if video is 30 FPS)

os.makedirs(FRAME_DIR, exist_ok=True)

# === STEP 1: Extract Frames from Videos === #
def extract_frames(video_path, save_dir, step=30):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    saved = 0
    success, frame = cap.read()
    while success:
        if frame_count % step == 0:
            frame = cv2.resize(frame, FRAME_SIZE)
            fname = f"frame_{frame_count:05d}.jpg"
            cv2.imwrite(os.path.join(save_dir, fname), frame)
            saved += 1
        success, frame = cap.read()
        frame_count += 1
    cap.release()
    return saved

# === STEP 2: Label Frames with Scene Using Places365 === #
def load_places365_model():
    model = resnet18(num_classes=365)
    weight_path = os.path.join(MODEL_DIR, "resnet18_places365.pth.tar")
    checkpoint = torch.load(weight_path, map_location=torch.device('cpu'))
    state_dict = {str.replace(k, 'module.', ''): v for k, v in checkpoint['state_dict'].items()}
    model.load_state_dict(state_dict)
    model.eval()
    return model

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# List of 365 scene labels
with open(os.path.join(VIDEO_DIR, "categories_places365.txt")) as f:
    scene_categories = [line.strip().split(" ")[0][3:] for line in f.readlines()]

def label_scene(model, frame_path):
    img = Image.open(frame_path).convert("RGB")
    input_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        logit = model(input_tensor)
    category_idx = torch.argmax(logit).item()
    return scene_categories[category_idx]

# === Main Script to Process All Videos === #
def main():
    model = load_places365_model()
    with open(SCENE_LABEL_FILE, 'w') as out:
        out.write("video_id,frame_path,scene_label\n")
        for i in tqdm(range(254)):
            video_id = f"{i:06d}"
            video_path = os.path.join(VIDEO_DIR, f"{video_id}.mp4")
            frame_out_dir = os.path.join(FRAME_DIR, video_id)
            extract_frames(video_path, frame_out_dir, step=FRAME_STEP)
            for fname in sorted(os.listdir(frame_out_dir)):
                fpath = os.path.join(frame_out_dir, fname)
                label = label_scene(model, fpath)
                out.write(f"{video_id},{fpath},{label}\n")

if __name__ == '__main__':
    main()
