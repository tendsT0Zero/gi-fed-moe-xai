import torch.nn as nn

class ClassifierHead(nn.Module):
    def __init__(self, in_dim=1024, num_classes=8, dropout=0.3):
        """
        Classification Head: LayerNorm -> Dropout -> Linear
        """
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(p=dropout),
            nn.Linear(in_dim, num_classes)
        )
        
    def forward(self, x):
        return self.head(x)
