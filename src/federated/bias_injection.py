import torch
from torchvision import transforms

def add_shortcut_marker(image, size=20, color=(255, 0, 0)):
    """
    Adds a colored box (shortcut marker) to the top-left corner of the image.
    This simulates an artifact like a watermark.
    """
    # Assuming image is PIL Image or Tensor. 
    # Let's handle Tensor for simplicity since it's already resized.
    # If it's a tensor [C, H, W]
    if isinstance(image, torch.Tensor):
        c_val = torch.tensor(color).view(3, 1, 1) / 255.0
        # Normalization might mess this up, so apply before normalization if possible.
        # But this is just a proxy, so let's overwrite the region.
        img_copy = image.clone()
        for c in range(3):
            img_copy[c, :size, :size] = c_val[c]
        return img_copy
    return image

# Note: Since Phase B operates on CACHED features, this shortcut must be 
# applied during Phase A to create a separate "biased" cache for the specific clients.
