import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import numpy as np
import pandas as pd
import os
from torch.utils.data import DataLoader, random_split
from models.hybrid_model import HybridModel
from data.prepare_kvasir import KvasirDataset
from evaluate import evaluate

def train_centralized(config_path="config/base_config.yaml"):
    """
    Centralized training for Phase C (Sanity check vs base paper).
    Uses a 70:10:20 split.
    """
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    dataset_path = cfg.get("dataset_path", "data/kvasir-dataset")
    full_dataset = KvasirDataset(dataset_path)
    
    # 70/10/20 split
    total_len = len(full_dataset)
    train_len = int(0.7 * total_len)
    val_len = int(0.1 * total_len)
    test_len = total_len - train_len - val_len
    
    generator = torch.Generator().manual_seed(42)
    train_ds, val_ds, test_ds = random_split(full_dataset, [train_len, val_len, test_len], generator=generator)
    
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=cfg['batch_size'], shuffle=False, num_workers=2)
    
    model = HybridModel(num_classes=8, use_moe=True).to(device)
    
    # Phase C: unfreeze last part of backbone
    model.vit.unfreeze_last_n_blocks(n=2)
    model.maxvit.unfreeze_last_n_stages(n=1)
    
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg['lr'])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])
    
    epochs = 10 # Base paper might use more, but for Kaggle limits keep it reasonable
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits, _, aux_loss = model(x)
            loss = criterion(logits, y) + 0.01 * aux_loss
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss/len(train_loader):.4f}")
        
    # Evaluate on Test Set
    model.eval()
    all_preds, all_probs, all_true = [], [], []
    with torch.no_grad():
        for x, y, _ in test_loader:
            x, y = x.to(device), y.numpy()
            logits, _, _ = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            
            all_true.extend(y)
            all_preds.extend(preds)
            all_probs.extend(probs)
            
    metrics = evaluate(np.array(all_true), np.array(all_preds), np.array(all_probs))
    
    os.makedirs("results/logs", exist_ok=True)
    pd.DataFrame([metrics]).to_csv("results/logs/centralized_sanity_check_results.csv", index=False)
    
    print("\n--- Centralized Sanity Check Results ---")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['f1']:.4f}")
    print(f"AUC:      {metrics['auc']:.4f}")
    
    return model

if __name__ == "__main__":
    pass
