"""FL Server: aggregation strategies and weight computation."""
import torch
import numpy as np


def get_shared_keys(model_state_dict, strategy):
    """Determines which model parameters are aggregated by the server.

    Sharing rules per strategy:
        fedavg / fedprox  — all parameters
        fedbn             — everything except LayerNorm parameters
        fedper / xai_weighted — projection layers only (gate + head stay local)
    """
    shared = []
    for key in model_state_dict.keys():
        if strategy in ('fedavg', 'fedprox'):
            shared.append(key)
        elif strategy == 'fedbn':
            # Keep normalisation-layer parameters local
            if 'norm' not in key.lower() or 'proj' in key.lower():
                shared.append(key)
        elif strategy in ('fedper', 'xai_weighted'):
            if 'proj_vit' in key or 'proj_max' in key:
                shared.append(key)
        else:
            raise ValueError(f"Unknown FL strategy: {strategy}")
    return shared


def aggregate(client_states, client_weights, shared_keys):
    """Weighted average aggregation of shared parameters.

    Args:
        client_states: list of dicts — shared state per client.
        client_weights: list of floats summing to 1.0.
        shared_keys: parameter names to aggregate.

    Returns:
        Aggregated global state dict (CPU tensors).
    """
    if not client_states:
        raise ValueError("No client states to aggregate")

    global_state = {}
    for key in shared_keys:
        stacked = torch.stack([
            w * cs[key].float()
            for cs, w in zip(client_states, client_weights)
        ])
        global_state[key] = stacked.sum(dim=0)
    return global_state


def xai_weights(n_k_list, S_k_list):
    """XAI-consistency-weighted aggregation: w_k = (n_k * S_k) / sum(n_j * S_j).

    Clients with higher explanation consistency get more influence.
    S_k values are clamped to [0, 1] to prevent negative weights.
    Falls back to uniform if all weights are zero.
    """
    n = np.array(n_k_list, dtype=np.float64)
    s = np.clip(np.array(S_k_list, dtype=np.float64), 0.0, 1.0)
    raw = n * s
    total = raw.sum()
    if total < 1e-12:
        return (np.ones_like(n) / len(n)).tolist()
    return (raw / total).tolist()


def standard_weights(n_k_list):
    """Standard FedAvg weights: w_k = n_k / sum(n_j)."""
    n = np.array(n_k_list, dtype=np.float64)
    total = n.sum()
    if total < 1e-12:
        return (np.ones_like(n) / len(n)).tolist()
    return (n / total).tolist()


def compute_comm_cost_mb(shared_state):
    """Communication cost in MB for one upload+download of the shared state.

    Assumes float32 (4 bytes per parameter).  Both directions counted.
    """
    total_params = sum(v.numel() for v in shared_state.values())
    return (total_params * 4 * 2) / (1024 * 1024)
