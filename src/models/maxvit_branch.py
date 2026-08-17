import torch
import torch.nn as nn
import timm

class MaxViTBranch(nn.Module):
    def __init__(self, backbone_name="maxvit_large_tf_224.in21k", pretrained=True):
        super().__init__()
        # Load pre-trained MaxViT without the classification head
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        
    def forward(self, x):
        return self.backbone(x)

    def freeze(self):
        for param in self.parameters():
            param.requires_grad = False
            
    def unfreeze_last_n_stages(self, n=1):
        # Specific to timm MaxViT structure
        for param in self.parameters():
            param.requires_grad = False
        if n > 0:
            # Unfreeze the last few stages/blocks based on timm's maxvit implementation
            # MaxViT has stages
            for stage in self.backbone.stages[-n:]:
                for param in stage.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True
            if hasattr(self.backbone, 'head'):
                for param in self.backbone.head.parameters():
                    param.requires_grad = True
