"""ViT-L/32 feature extractor branch.

Used in Phase A (feature extraction) and Phase C (full fine-tuning).
Frozen during Phase B — only cached features are used.
"""
import torch
import torch.nn as nn
import timm


class ViTBranch(nn.Module):
    def __init__(self, backbone_name="vit_large_patch32_224.orig_in21k", pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0
        )

    def forward(self, x):
        return self.backbone(x)

    def get_feature_dim(self):
        """Returns the output feature dimensionality of the backbone."""
        return self.backbone.num_features

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze_last_n_blocks(self, n=2):
        """Unfreezes the last *n* transformer blocks plus the final norm."""
        self.freeze()
        if n > 0:
            for block in self.backbone.blocks[-n:]:
                for param in block.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True
