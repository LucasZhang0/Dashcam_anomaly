import os
import cv2
import torch
import torch.nn as nn
import numpy as np
from torchvision import transforms
from PIL import Image
from Old_scripts.model import Autoencoder 

# === CONFIG === #
VIDEO_PATH = "./non_dashcam_video.mp4"
FRAME_DIR = "./temp_test_frames"
MODEL_PATH = "./models/autoencoder.pth"
IMG_SIZE = (128, 128)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THRESHOLD = 0.01  # Adjust depending on test output

# === FRAME EXTRACTION === #
def extract_frames(video_path, output_dir, step=30):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    count = 0
    saved = 0
    success, frame = cap.read()
    while success:
        if count % step == 0:
            resized = cv2.resize(frame, IMG_SIZE)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            cv2.imwrite(os.path.join(output_dir, f"frame_{count:05d}.jpg"), gray)
            saved += 1
        success, frame = cap.read()
        count += 1
    cap.release()
    return saved

# === LOAD AUTOENCODER === #
def load_model(path):
    model = Autoencoder()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

# === MAIN EVALUATION === #
def test_video():
    extract_frames(VIDEO_PATH, FRAME_DIR)
    model = load_model(MODEL_PATH)
    transform = transforms.Compose([
        transforms.Resize(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    anomaly_scores = []
    for fname in sorted(os.listdir(FRAME_DIR)):
        img_path = os.path.join(FRAME_DIR, fname)
        img = Image.open(img_path).convert("L")
        input_tensor = transform(img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            output = model(input_tensor)
        mse = nn.functional.mse_loss(output, input_tensor).item()
        anomaly_scores.append((fname, mse))

    # Print top anomalies
    print("\nTop Anomalies (MSE > threshold):")
    for fname, score in anomaly_scores:
        if score > THRESHOLD:
            print(f"{fname}: {score:.5f}")

    # Optionally save scores
    np.savetxt("test_anomaly_scores.csv", anomaly_scores, delimiter=",", fmt="%s", header="frame,mse", comments='')

if __name__ == "__main__":
    test_video()
