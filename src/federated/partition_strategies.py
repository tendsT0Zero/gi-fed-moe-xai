# Uses dirichlet_partition from data/partition_dirichlet.py.
# This file is kept as an interface for extending to quantity skew or feature skew.

from data.partition_dirichlet import dirichlet_partition
import numpy as np

def partition_quantity_skew(labels, num_clients, seed=42):
    """
    Quantity skew - clients have the same label distribution but different sizes.
    Simulated using log-normal distribution.
    """
    rng = np.random.default_rng(seed)
    # Generate random sizes
    sizes = rng.lognormal(mean=1.0, sigma=0.5, size=num_clients)
    sizes = sizes / sizes.sum()
    
    client_idxs = [[] for _ in range(num_clients)]
    
    n_classes = labels.max() + 1
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        
        splits = (np.cumsum(sizes) * len(idx_c)).astype(int)[:-1]
        for client_id, idx_split in enumerate(np.split(idx_c, splits)):
            client_idxs[client_id].extend(idx_split.tolist())
            
    return client_idxs
