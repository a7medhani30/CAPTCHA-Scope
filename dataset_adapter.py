"""Optional PyTorch Dataset adapter for the supplied CAPTCHA-Scope CSV splits."""
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from preprocessing.preprocessing import read_grayscale, apply_preprocessing, resize_and_pad, normalize_image
from augmentation.augmentation import augment_image

class CaptchaImageDataset(Dataset):
    """Returns (image_tensor, label), optionally with metadata.

    image_tensor shape: [1, 32, 256], dtype float32, values in [0,1].
    Augmentation is enabled only when augment=True (normally train split only).
    """
    def __init__(self, root, split="train", target_height=32, target_width=256,
                 preprocessing="raw", augment=False, return_metadata=False,
                 seed=None):
        self.root = Path(root)
        self.csv_path = self.root / f"{split}.csv"
        if not self.csv_path.exists():
            raise FileNotFoundError(self.csv_path)
        self.frame = pd.read_csv(self.csv_path)
        self.target_height = target_height
        self.target_width = target_width
        self.preprocessing = preprocessing
        self.augment = augment
        self.return_metadata = return_metadata
        self.seed = seed
        if "path" not in self.frame or "label" not in self.frame:
            raise ValueError("CSV must contain path and label columns")

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        image = read_grayscale(self.root / row["path"])
        image = apply_preprocessing(image, self.preprocessing)
        image = resize_and_pad(image, self.target_height, self.target_width)
        if self.augment:
            # Per-item seed is deterministic for a fixed seed/epoch; change seed between epochs
            # in the training loop if fresh augmentations every epoch are desired.
            rng = np.random.default_rng(None if self.seed is None else self.seed + int(index))
            image = augment_image(image, rng=rng)
        tensor = torch.from_numpy(normalize_image(image)).unsqueeze(0)
        label = str(row["label"])
        if self.return_metadata:
            meta = {k: row[k] for k in self.frame.columns if k not in ("path",)}
            return tensor, label, meta
        return tensor, label
