"""Unified interface for client-data partitioning strategies."""
import numpy as np
from data.partition_dirichlet import dirichlet_partition, quantity_skew_partition


def get_partition(labels, num_clients, strategy='dirichlet',
                  alpha=0.1, seed=42):
    """Returns client index lists for a given partitioning strategy.

    Args:
        labels:      Array of integer class labels.
        num_clients: Number of FL clients.
        strategy:    'dirichlet' or 'quantity_skew'.
        alpha:       Dirichlet concentration (only for 'dirichlet').
        seed:        Random seed.

    Returns:
        List[List[int]] — dataset indices per client.
    """
    if strategy == 'dirichlet':
        return dirichlet_partition(labels, num_clients, alpha, seed=seed)
    elif strategy == 'quantity_skew':
        return quantity_skew_partition(labels, num_clients, seed=seed)
    else:
        raise ValueError(f"Unknown partition strategy: {strategy}")
