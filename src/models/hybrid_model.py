"""Hybrid ViT–MaxViT model assembly.

Two variants:
    HybridModel           — full model with backbones  (Phase A/C)
    LightweightPhaseBModel — projection+gate+head only (Phase B, cached features)

Both return (logits, gate_info, aux_loss) for a consistent API.
"""
import torch
import torch.nn as nn

from .vit_branch import ViTBranch
from .maxvit_branch import MaxViTBranch
from .projection import Projection
from .gate_scalar import ScalarGate
from .gate_moe import MoEGate
from .classifier_head import ClassifierHead


def _build_gate(gate_type, dim, num_experts, top_k, expert_hidden):
    """Factory for gate module."""
    if gate_type == 'moe':
        return MoEGate(dim=dim, num_experts=num_experts,
                       top_k=top_k, hidden=expert_hidden)
    elif gate_type == 'scalar':
        return ScalarGate(dim=dim)
    else:
        raise ValueError(f"Unknown gate_type: {gate_type!r}. Use 'moe' or 'scalar'.")


class HybridModel(nn.Module):
    """Full Hybrid ViT-L/32 + MaxViT-L model for Phase A/C.

    Backbone feature dimensions are auto-detected from timm.
    """

    def __init__(self, num_classes=8, gate_type='moe', fusion_dim=1024,
                 dropout=0.3, num_experts=4, top_k=2, expert_hidden=512,
                 vit_backbone='vit_large_patch32_224.orig_in21k',
                 maxvit_backbone='maxvit_large_tf_224.in21k',
                 pretrained=True):
        super().__init__()

        # Backbones
        self.vit = ViTBranch(backbone_name=vit_backbone, pretrained=pretrained)
        self.maxvit = MaxViTBranch(backbone_name=maxvit_backbone, pretrained=pretrained)

        # Auto-detect backbone output dimensions
        vit_dim = self.vit.get_feature_dim()
        maxvit_dim = self.maxvit.get_feature_dim()

        # Projections to shared latent space
        self.proj_vit = Projection(in_dim=vit_dim, out_dim=fusion_dim)
        self.proj_max = Projection(in_dim=maxvit_dim, out_dim=fusion_dim)

        # Gate
        self.gate = _build_gate(gate_type, fusion_dim, num_experts, top_k, expert_hidden)

        # Classifier
        self.classifier_head = ClassifierHead(
            in_dim=fusion_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, x):
        f_vit = self.vit(x)
        f_max = self.maxvit(x)

        p_vit = self.proj_vit(f_vit)
        p_max = self.proj_max(f_max)

        fused, gate_info, aux_loss = self.gate(p_vit, p_max)
        logits = self.classifier_head(fused)

        return logits, gate_info, aux_loss


class LightweightPhaseBModel(nn.Module):
    """Lightweight proxy model for Phase B that operates on pre-extracted
    backbone features.  No backbone parameters — only projection + gate + head.

    Args:
        vit_dim / maxvit_dim: must match the cached feature dimensions
                              (auto-detected from the .npz shape at load time).
        gate_type: ``'moe'`` or ``'scalar'`` — enables gate-type ablation.
    """

    def __init__(self, num_classes=8, gate_type='moe', fusion_dim=1024,
                 dropout=0.3, num_experts=4, top_k=2, expert_hidden=512,
                 vit_dim=1024, maxvit_dim=1024):
        super().__init__()

        self.proj_vit = Projection(in_dim=vit_dim, out_dim=fusion_dim)
        self.proj_max = Projection(in_dim=maxvit_dim, out_dim=fusion_dim)

        self.gate = _build_gate(gate_type, fusion_dim, num_experts, top_k, expert_hidden)

        self.classifier_head = ClassifierHead(
            in_dim=fusion_dim, num_classes=num_classes, dropout=dropout)

    def forward(self, f_vit, f_max):
        """
        Args:
            f_vit: Pre-extracted ViT features  [B, vit_dim].
            f_max: Pre-extracted MaxViT features [B, maxvit_dim].

        Returns:
            (logits, gate_info, aux_loss) — same signature as HybridModel.
        """
        p_vit = self.proj_vit(f_vit)
        p_max = self.proj_max(f_max)

        fused, gate_info, aux_loss = self.gate(p_vit, p_max)
        logits = self.classifier_head(fused)

        return logits, gate_info, aux_loss
