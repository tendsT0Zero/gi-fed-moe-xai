import torch
import torch.nn as nn

class ScalarGate(nn.Module):
    def __init__(self, dim):
        """
        Replication of original paper's scalar sigmoid gate.
        Eq. 6-7 from base paper.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, 1)
        )
        
    def forward(self, f_vit, f_max):
        # Concatenate features
        concat_feats = torch.cat([f_vit, f_max], dim=-1)
        # Compute scalar gate value g \in (0, 1)
        g = torch.sigmoid(self.mlp(concat_feats))
        # Fuse
        fused = g * f_vit + (1 - g) * f_max
        return fused, g, 0.0 # 0.0 is dummy aux_loss for compatibility
