import torch.nn as nn

class Projection(nn.Module):
    def __init__(self, in_dim, out_dim=1024):
        """
        Shared latent projection layer to project backbone features 
        to a common dimensionality (Df=1024).
        """
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        
    def forward(self, x):
        return self.proj(x)
