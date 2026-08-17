"""
Non-IID client partitioning strategies for Federated Learning.

Implements:
1. Label-skew via Dirichlet distribution (primary)
2. Quantity skew via log-normal sizes

Saves partition manifests as JSON for reproducibility.
"""
import numpy as np
import json
import os


def dirichlet_partition(labels, num_clients, alpha, seed=42, min_samples=1):
    """Partitions dataset indices using Dirichlet distribution for label skew.

    Args:
        labels: Array of integer class labels.
        num_clients: Number of FL clients.
        alpha: Dirichlet concentration (lower = more non-IID).
        seed: Random seed for reproducibility.
        min_samples: Minimum samples guaranteed per client.

    Returns:
        List of lists — client_idxs[k] has dataset indices for client k.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1
    client_idxs = [[] for _ in range(num_clients)]

    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]

        for client_id, idx_split in enumerate(np.split(idx_c, splits)):
            client_idxs[client_id].extend(idx_split.tolist())

    # Guarantee minimum samples per client by donating from the largest
    for k in range(num_clients):
        while len(client_idxs[k]) < min_samples:
            largest = max(range(num_clients), key=lambda i: len(client_idxs[i]))
            if len(client_idxs[largest]) <= min_samples:
                break  # cannot donate without starving
            donated = client_idxs[largest].pop()
            client_idxs[k].append(donated)

    return client_idxs


def quantity_skew_partition(labels, num_clients, seed=42):
    """Quantity skew: similar label distributions but different client sizes.

    Client sizes are drawn from a log-normal distribution.

    Args:
        labels: Array of integer class labels.
        num_clients: Number of FL clients.
        seed: Random seed.

    Returns:
        List of lists of dataset indices per client.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n_classes = int(labels.max()) + 1

    sizes = rng.lognormal(mean=1.0, sigma=0.5, size=num_clients)
    sizes = sizes / sizes.sum()

    client_idxs = [[] for _ in range(num_clients)]

    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        splits = (np.cumsum(sizes) * len(idx_c)).astype(int)[:-1]
        for client_id, idx_split in enumerate(np.split(idx_c, splits)):
            client_idxs[client_id].extend(idx_split.tolist())

    return client_idxs


def save_partition_splits(labels, num_clients_list, alphas,
                          out_dir="data/splits", seed=42):
    """Generates and saves partition manifests as JSON for every
    (num_clients, alpha) combination.

    JSON format: a plain list-of-lists (client_idxs).
    """
    os.makedirs(out_dir, exist_ok=True)
    labels = np.asarray(labels)

    for num_clients in num_clients_list:
        for alpha in alphas:
            client_idxs = dirichlet_partition(labels, num_clients, alpha, seed=seed)
            out_file = os.path.join(out_dir, f"alpha_{alpha}_clients_{num_clients}.json")

            with open(out_file, 'w') as f:
                json.dump(client_idxs, f)

            sizes = [len(c) for c in client_idxs]
            print(f"Saved: {out_file}  |  samples/client: {sizes}")
