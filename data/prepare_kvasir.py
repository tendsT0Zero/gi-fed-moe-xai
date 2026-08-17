import os
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class KvasirDataset(Dataset):
    def __init__(self, root_dir, transform=None, is_augmented_cache_run=False):
        """
        Args:
            root_dir (string): Directory with all the images (e.g., kvasir-dataset).
            transform (callable, optional): Optional transform to be applied on a sample.
            is_augmented_cache_run (bool): If true, applies heavier augmentations for XAI consistency caching.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_augmented_cache_run = is_augmented_cache_run
        
        self.classes = sorted(os.listdir(root_dir))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        
        self.image_paths = []
        self.labels = []
        self.image_ids = []  # For tracking across cached features
        
        for cls_name in self.classes:
            cls_dir = os.path.join(root_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for img_name in os.listdir(cls_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(cls_dir, img_name))
                    self.labels.append(self.class_to_idx[cls_name])
                    self.image_ids.append(f"{cls_name}_{img_name}")
                    
        # Define default transform if none provided
        if self.transform is None:
            if not self.is_augmented_cache_run:
                # Clean transform (Base paper Eq. 1 equivalent)
                self.transform = transforms.Compose([
                    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])
            else:
                # Augmented transform for S_k consistency check
                self.transform = transforms.Compose([
                    transforms.RandomResizedCrop(224, scale=(0.9, 1.1), interpolation=transforms.InterpolationMode.BICUBIC),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(15),
                    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2), # Mild noise
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        img_id = self.image_ids[idx]

        if self.transform:
            image = self.transform(image)

        return image, label, img_id

def get_kvasir_loader(root_dir, batch_size=32, shuffle=False, is_augmented=False, num_workers=4):
    dataset = KvasirDataset(root_dir, is_augmented_cache_run=is_augmented)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    return loader
