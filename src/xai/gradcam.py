"""Grad-CAM / Grad-CAM++ for the Hybrid ViT–MaxViT model.

Uses pytorch-grad-cam with a reshape transform for ViT tokens.
"""
import torch
import numpy as np
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


class HybridModelWrapper(torch.nn.Module):
    """Wraps HybridModel so it returns only logits (required by pytorch-grad-cam)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        logits, _, _ = self.model(x)
        return logits


def reshape_transform_vit(tensor, height=7, width=7):
    """Reshape ViT token output to spatial feature map for Grad-CAM.

    ViT-L/32 at 224x224: patch_size=32  → 7x7 grid + 1 CLS token.
    Input:  (B, 50, 1024)
    Output: (B, 1024, 7, 7)
    """
    if tensor.ndim == 3:
        result = tensor[:, 1:, :]            # drop CLS token
        if result.shape[1] == height * width:
            result = result.reshape(
                result.size(0), height, width, result.size(2))
            return result.permute(0, 3, 1, 2)
    return tensor


def get_cam_extractor(model, target_layers, use_plus_plus=True,
                      reshape_transform=None):
    """Initialises a GradCAM or GradCAM++ extractor.

    Args:
        model:             HybridModel (full, with backbones).
        target_layers:     list of nn.Module to attach hooks to.
        use_plus_plus:     GradCAM++ (True) or vanilla GradCAM (False).
        reshape_transform: callable for ViT token reshaping (pass
                           ``reshape_transform_vit`` for ViT layers).
    """
    wrapped = HybridModelWrapper(model)
    cls = GradCAMPlusPlus if use_plus_plus else GradCAM

    # Ensure gradients flow through target layers
    for layer in target_layers:
        for p in layer.parameters():
            p.requires_grad = True

    return cls(model=wrapped, target_layers=target_layers,
               reshape_transform=reshape_transform)


def generate_cam(cam_extractor, input_tensor, target_class=None):
    """Generates a CAM heatmap.

    Args:
        cam_extractor: initialised extractor from ``get_cam_extractor``.
        input_tensor:  [B, C, H, W] (typically B=1).
        target_class:  int or None (None → highest scoring class).

    Returns:
        numpy array [H, W] — grayscale CAM.
    """
    targets = ([ClassifierOutputTarget(target_class)]
               if target_class is not None else None)
    grayscale_cam = cam_extractor(input_tensor=input_tensor, targets=targets)
    return grayscale_cam[0, :]
