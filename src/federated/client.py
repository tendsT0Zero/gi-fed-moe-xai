"""FL Client: local training loop and state management for Phase B."""
import time
import torch
import torch.nn as nn
import torch.optim as optim


def local_train(model, f_vit, f_max, labels,
                epochs=2, lr=0.001, batch_size=32,
                device='cuda', strategy='fedavg',
                global_model_state=None, mu=0.01,
                aux_loss_weight=0.01, label_smoothing=0.05):
    """Trains a LightweightPhaseBModel on cached features.

    Returns:
        (trained_model, wall_clock_seconds)
    """
    model.train()
    model.to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    dataset = torch.utils.data.TensorDataset(f_vit, f_max, labels)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True)

    start = time.time()

    for _epoch in range(epochs):
        for b_vit, b_max, y in loader:
            b_vit = b_vit.to(device)
            b_max = b_max.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits, _gate_info, aux_loss = model(b_vit, b_max)

            loss = criterion(logits, y) + aux_loss_weight * aux_loss

            # FedProx proximal term
            if strategy == 'fedprox' and global_model_state is not None:
                prox = torch.tensor(0.0, device=device)
                for name, param in model.named_parameters():
                    if name in global_model_state:
                        g_param = global_model_state[name].to(device)
                        prox = prox + ((param - g_param) ** 2).sum()
                loss = loss + (mu / 2.0) * prox

            loss.backward()
            optimizer.step()

    return model, time.time() - start


def load_shared(model, global_state, shared_keys):
    """Copies global shared parameters into the local model."""
    state = model.state_dict()
    for key in shared_keys:
        if key in global_state and key in state:
            state[key] = global_state[key].clone()
    model.load_state_dict(state)
    return model


def extract_shared_state(model, shared_keys):
    """Extracts shared parameters as CPU tensors for server aggregation."""
    state = model.state_dict()
    return {k: state[k].clone().cpu() for k in shared_keys if k in state}
