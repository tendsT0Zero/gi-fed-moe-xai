import numpy as np
import json
import os

def dirichlet_partition(labels, num_clients, alpha, seed=42):
    """
    Partitions dataset indices among clients using a Dirichlet distribution for label skew.
    """
    rng = np.random.default_rng(seed)
    n_classes = labels.max() + 1
    client_idxs = [[] for _ in range(num_clients)]
    
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        # Handle small rounding errors
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        
        for client_id, idx_split in enumerate(np.split(idx_c, splits)):
            client_idxs[client_id].extend(idx_split.tolist())
            
    return client_idxs

def save_partition_splits(labels, num_clients_list, alphas, out_dir="data/splits"):
    """
    Generates and saves the partition manifests as JSON files.
    """
    os.makedirs(out_dir, exist_ok=True)
    labels = np.array(labels)
    
    for num_clients in num_clients_list:
        for alpha in alphas:
            client_idxs = dirichlet_partition(labels, num_clients, alpha)
            out_file = os.path.join(out_dir, f"alpha_{alpha}_clients_{num_clients}.json")
            with open(out_file, 'w') as f:
                json.dump(client_idxs, f)
            print(f"Saved partition to {out_file}")

if __name__ == "__main__":
    # Example usage (will be called from notebook)
    # mock_labels = np.random.randint(0, 8, 1000)
    # save_partition_splits(mock_labels, [5, 10], [0.1, 1.0])
    pass
