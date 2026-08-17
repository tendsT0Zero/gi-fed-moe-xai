import torch
import torch.nn as nn
import torch.optim as optim

def local_train(model, f_vit, f_max, labels, epochs=2, lr=0.001, batch_size=32, device='cuda', strategy="fedavg", global_model_state=None, mu=0.01):
    """
    Trains a lightweight model on cached features (Phase B).
    """
    model.train()
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    
    dataset = torch.utils.data.TensorDataset(f_vit, f_max, labels)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        for b_vit, b_max, y in loader:
            b_vit, b_max, y = b_vit.to(device), b_max.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits, aux_loss = model(b_vit, b_max)
            
            loss = criterion(logits, y) + 0.01 * aux_loss # aux_loss_weight=0.01
            
            # FedProx proximal term
            if strategy == "fedprox" and global_model_state is not None:
                proximal_term = 0.0
                for name, param in model.named_parameters():
                    if name in global_model_state:
                        proximal_term += (mu / 2) * torch.norm((param - global_model_state[name].to(device)))**2
                loss += proximal_term
                
            loss.backward()
            optimizer.step()
            
    return model

def load_shared(local_model, global_state, shared_keys):
    """
    Loads shared parameters from global state into local model.
    """
    model_state = local_model.state_dict()
    for k in shared_keys:
        if k in global_state:
            model_state[k] = global_state[k].clone()
    local_model.load_state_dict(model_state)
    return local_model

def extract_shared_state(local_model, shared_keys):
    """
    Extracts only the shared parameters to send to the server.
    """
    model_state = local_model.state_dict()
    shared_state = {k: model_state[k].clone().cpu() for k in shared_keys}
    return shared_state
