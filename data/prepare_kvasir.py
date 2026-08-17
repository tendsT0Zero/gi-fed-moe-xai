"""
Dataset preparation for the Kvasir GI Disease Dataset.
Handles loading, transforms, and data loaders.

Preprocessing replicates base paper Section 3.2:
- Resize to 224x224, bicubic interpolation
- Normalize with ImageNet mean/std (paper Eq. 1)
- Augmentation: horizontal flip, rotation +/-15 deg, affine, mild blur
"""
import os
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image


# ImageNet normalization constants (paper Eq. 1)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class KvasirDataset(Dataset):
    """Kvasir GI Disease Dataset loader.

    Expects root_dir to contain subdirectories named by class,
    each containing .jpg/.png images.
    """

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform if transform is not None else get_clean_transform()

        self.classes = sorted(
            d for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d))
        )
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.idx_to_class = {i: cls for cls, i in self.class_to_idx.items()}

        self.image_paths = []
        self.labels = []
        self.image_ids = []

        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            for img_name in sorted(os.listdir(cls_dir)):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])
                    self.image_ids.append(f"{cls_name}/{img_name}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        img_id = self.image_ids[idx]
        image = self.transform(image)
        return image, label, img_id


# ---------------------------------------------------------------------------
# Transform factories
# ---------------------------------------------------------------------------

def get_clean_transform():
    """Base paper preprocessing: resize 224x224, bicubic, ImageNet norm."""
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_train_augmentation_transform():
    """Training augmentation matching base paper Section 3.2."""
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_augmented_cache_transform():
    """Mild augmentation for XAI self-consistency S_k computation.
    Tests whether model explanations are stable under small perturbations."""
    return transforms.Compose([
        transforms.RandomResizedCrop(
            224, scale=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


# ---------------------------------------------------------------------------
# DataLoader helpers
# ---------------------------------------------------------------------------

def get_kvasir_loader(root_dir, batch_size=32, shuffle=False,
                      transform=None, num_workers=2, pin_memory=True):
    """Creates a DataLoader for the Kvasir dataset.

    Returns:
        (DataLoader, KvasirDataset)
    """
    dataset = KvasirDataset(root_dir, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return loader, dataset


def create_centralized_splits(total_size, train_ratio=0.7, val_ratio=0.1, seed=42):
    """Creates deterministic 70:10:20 train/val/test index splits.

    Returns:
        (train_idxs, val_idxs, test_idxs)  — each a list of int indices.
    """
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(total_size, generator=generator).tolist()

    train_len = int(train_ratio * total_size)
    val_len = int(val_ratio * total_size)

    train_idxs = indices[:train_len]
    val_idxs = indices[train_len:train_len + val_len]
    test_idxs = indices[train_len + val_len:]
    return train_idxs, val_idxs, test_idxs


def create_global_test_split(total_size, test_ratio=0.2, seed=42):
    """Creates a deterministic global test split for FL experiments.

    Returns:
        (train_indices, test_indices)
    """
    rng = np.random.RandomState(seed)
    indices = np.arange(total_size)
    rng.shuffle(indices)
    test_size = int(test_ratio * total_size)
    return indices[test_size:].tolist(), indices[:test_size].tolist()
