"""MaxViT-L feature extractor branch.

Used in Phase A (feature extraction) and Phase C (full fine-tuning).
Frozen during Phase B — only cached features are used.
"""
import torch
import torch.nn as nn
import timm


class MaxViTBranch(nn.Module):
    def __init__(self, backbone_name="maxvit_large_tf_224.in21k", pretrained=True):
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

    def unfreeze_last_n_stages(self, n=1):
        """Unfreezes the last *n* stages plus final norm/head layers.

        Works with timm MaxViT structure which organises blocks into
        `self.backbone.stages`.  Handles older (< 1.0) and newer timm
        versions gracefully.
        """
        self.freeze()
        if n <= 0:
            return

        # Unfreeze stages
        if hasattr(self.backbone, 'stages'):
            for stage in self.backbone.stages[-n:]:
                for param in stage.parameters():
                    param.requires_grad = True

        # Unfreeze final normalisation / head
        for attr in ('norm', 'head', 'head_norm'):
            layer = getattr(self.backbone, attr, None)
            if layer is not None:
                for param in layer.parameters():
                    param.requires_grad = True
