import torch
import torch.nn as nn

class MoEGate(nn.Module):
    def __init__(self, dim, num_experts=4, top_k=2, hidden=512):
        """
        NEW architectural contribution: Sparse MoE Router + Experts.
        """
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Router network to compute expert assignment probabilities
        self.router = nn.Linear(2 * dim, num_experts)
        
        # Experts: simple MLPs
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, dim)
            )
            for _ in range(num_experts)
        ])

    def forward(self, f_vit, f_max):
        x = torch.cat([f_vit, f_max], dim=-1)
        
        # Router logits and probabilities
        logits = self.router(x)
        probs = torch.softmax(logits, dim=-1)
        
        # Top-k selection
        topk_val, topk_idx = logits.topk(self.top_k, dim=-1)
        weights = torch.softmax(topk_val, dim=-1)

        out = torch.zeros(x.size(0), f_vit.size(-1), device=x.device)
        
        # Dispatch to experts
        for slot in range(self.top_k):
            idx = topk_idx[:, slot]
            w = weights[:, slot].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = (idx == e)
                if mask.any():
                    # Process only the items assigned to this expert in this slot
                    out[mask] += w[mask] * self.experts[e](x[mask])

        # Load-balancing auxiliary loss (importance loss)
        importance = probs.mean(dim=0)
        aux_loss = self.num_experts * (importance * importance).sum()
        
        return out, probs, aux_loss
