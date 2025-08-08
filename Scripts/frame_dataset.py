import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset
import os

class FrameDataset(Dataset):
    def __init__(self, csv_file, label_to_idx=None, transform=None):
        self.samples = []
        self.use_labels = label_to_idx is not None
        self.transform = transform if transform else transforms.ToTensor()

        with open(csv_file, 'r') as f:
            next(f)  # skip header
            for line in f:
                video_id, frame_path, scene_label = line.strip().split(",")
                if os.path.exists(frame_path):
                    if self.use_labels and scene_label in label_to_idx:
                        self.samples.append((frame_path, label_to_idx[scene_label]))
                    elif not self.use_labels:
                        self.samples.append((frame_path,))  # note the tuple

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        frame_path = sample[0]
        img = Image.open(frame_path).convert("RGB")
        img = self.transform(img)

        if self.use_labels:
            label_idx = sample[1]
            return img, torch.tensor(label_idx, dtype=torch.long)
        else:
            return img




"""import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

import os

class FrameDataset(Dataset):
    def __init__(self, csv_file, label_to_idx, transform=None):
        self.samples = []
        self.label_to_idx = label_to_idx
        with open(csv_file, 'r') as f:
            next(f)  # skip header
            for line in f:
                video_id, frame_path, scene_label = line.strip().split(",")
                if scene_label in label_to_idx and os.path.exists(frame_path):
                    self.samples.append((frame_path, label_to_idx[scene_label]))
        self.transform = transform if transform else transforms.ToTensor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        frame_path, label_idx = self.samples[idx]
        img = Image.open(frame_path).convert("RGB")
        img = self.transform(img)
        return img, torch.tensor(label_idx, dtype=torch.long)
"""