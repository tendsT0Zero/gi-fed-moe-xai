import torch
import torch.nn as nn
import timm

class ViTBranch(nn.Module):
    def __init__(self, backbone_name="vit_large_patch32_224.orig_in21k", pretrained=True):
        super().__init__()
        # Load pre-trained ViT without the classification head (num_classes=0)
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        
    def forward(self, x):
        return self.backbone(x)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
            
    def unfreeze_last_n_blocks(self, n=2):
        # Specific to timm ViT structure
        for param in self.parameters():
            param.requires_grad = False
        if n > 0:
            for block in self.backbone.blocks[-n:]:
                for param in block.parameters():
                    param.requires_grad = True
            for param in self.backbone.norm.parameters():
                param.requires_grad = True
