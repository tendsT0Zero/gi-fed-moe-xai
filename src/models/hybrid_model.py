import torch
import torch.nn as nn
from .vit_branch import ViTBranch
from .maxvit_branch import MaxViTBranch
from .projection import Projection
from .gate_scalar import ScalarGate
from .gate_moe import MoEGate
from .classifier_head import ClassifierHead

class HybridModel(nn.Module):
    def __init__(self, num_classes=8, use_moe=True, 
                 vit_dim=1024, maxvit_dim=1024, fusion_dim=1024,
                 dropout=0.3, num_experts=4, top_k=2, expert_hidden=512):
        """
        Full Hybrid Model orchestrating branches, projections, gate, and head.
        For Phase C (full fine-tuning).
        """
        super().__init__()
        
        # Note: Actual embedding dimensions depend on the specific timm models used.
        # ViT-L/32 typically has 1024 dim. MaxViT-L has its own specific feature dim (e.g., 1024).
        
        # Backbones
        self.vit = ViTBranch()
        self.maxvit = MaxViTBranch()
        
        # Projections
        self.proj_vit = Projection(in_dim=vit_dim, out_dim=fusion_dim)
        self.proj_max = Projection(in_dim=maxvit_dim, out_dim=fusion_dim)
        
        # Gate
        if use_moe:
            self.gate = MoEGate(dim=fusion_dim, num_experts=num_experts, top_k=top_k, hidden=expert_hidden)
        else:
            self.gate = ScalarGate(dim=fusion_dim)
            
        # Classifier
        self.classifier_head = ClassifierHead(in_dim=fusion_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x):
        # 1. Extract features
        f_vit = self.vit(x)
        f_max = self.maxvit(x)
        
        # 2. Project
        p_vit = self.proj_vit(f_vit)
        p_max = self.proj_max(f_max)
        
        # 3. Fuse
        fused, gate_info, aux_loss = self.gate(p_vit, p_max)
        
        # 4. Classify
        logits = self.classifier_head(fused)
        
        return logits, gate_info, aux_loss

class LightweightPhaseBModel(nn.Module):
    def __init__(self, num_classes=8, use_moe=True, fusion_dim=1024,
                 dropout=0.3, num_experts=4, top_k=2, expert_hidden=512,
                 vit_dim=1024, maxvit_dim=1024):
        """
        Lightweight proxy model for Phase B that takes pre-extracted backbone features.
        """
        super().__init__()
        # Projections
        self.proj_vit = Projection(in_dim=vit_dim, out_dim=fusion_dim)
        self.proj_max = Projection(in_dim=maxvit_dim, out_dim=fusion_dim)
        
        # Gate
        if use_moe:
            self.gate = MoEGate(dim=fusion_dim, num_experts=num_experts, top_k=top_k, hidden=expert_hidden)
        else:
            self.gate = ScalarGate(dim=fusion_dim)
            
        # Classifier
        self.classifier_head = ClassifierHead(in_dim=fusion_dim, num_classes=num_classes, dropout=dropout)
        
    def forward(self, f_vit, f_max):
        # f_vit, f_max are already computed by frozen backbones
        p_vit = self.proj_vit(f_vit)
        p_max = self.proj_max(f_max)
        
        fused, gate_info, aux_loss = self.gate(p_vit, p_max)
        logits = self.classifier_head(fused)
        
        return logits, aux_loss
