import torch
import numpy as np

def get_shared_keys(model_state_dict, strategy="fedper"):
    """
    Determines which parameters are sent to the server.
    """
    shared = []
    for k in model_state_dict.keys():
        if strategy == "fedper":
            # Only projection layers are shared
            if "proj_vit" in k or "proj_max" in k:
                shared.append(k)
        elif strategy == "fedavg" or strategy == "fedprox":
            # Everything is shared
            shared.append(k)
        elif strategy == "fedbn":
            # Everything except Batch/Layer Norm stats
            if "norm" not in k.lower():
                shared.append(k)
        elif strategy == "xai_weighted":
            # Similar to fedper but we'll use XAI weights for aggregation
            if "proj_vit" in k or "proj_max" in k:
                shared.append(k)
    return shared

def aggregate(client_states, client_weights, shared_keys):
    """
    Standard weighted average aggregation.
    """
    global_state = {}
    for key in shared_keys:
        stacked = torch.stack([w * cs[key].float() for cs, w in zip(client_states, client_weights)])
        global_state[key] = stacked.sum(dim=0)
    return global_state

def xai_weights(n_k_list, S_k_list):
    """
    Computes XAI-weighted aggregation weights.
    """
    raw = np.array(n_k_list) * np.array(S_k_list)
    return (raw / raw.sum()).tolist()

def standard_weights(n_k_list):
    """
    Computes standard FedAvg weights based on dataset size.
    """
    raw = np.array(n_k_list)
    return (raw / raw.sum()).tolist()
