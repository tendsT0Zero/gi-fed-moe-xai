"""Centralized training on cached features (Notebook 03 sanity check).

Trains both MoE-gate and scalar-gate variants and reports metrics
vs the base paper numbers.
"""
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import os

from src.models.hybrid_model import LightweightPhaseBModel
from src.evaluate import evaluate


def train_centralized_cached(
    f_vit, f_max, labels,
    train_idxs, val_idxs, test_idxs,
    gate_type='moe', epochs=30, lr=0.001,
    batch_size=32, fusion_dim=1024,
    num_experts=4, top_k=2, expert_hidden=512,
    num_classes=8, dropout=0.3,
    label_smoothing=0.05, aux_loss_weight=0.01,
    device='cuda', verbose=True,
):
    """Trains a LightweightPhaseBModel on cached features in centralized mode.

    Returns:
        dict with test_metrics, history DataFrame, training time, gate outputs.
    """
    vit_dim = f_vit.shape[1]
    maxvit_dim = f_max.shape[1]

    model = LightweightPhaseBModel(
        num_classes=num_classes, gate_type=gate_type,
        fusion_dim=fusion_dim, dropout=dropout,
        num_experts=num_experts, top_k=top_k, expert_hidden=expert_hidden,
        vit_dim=vit_dim, maxvit_dim=maxvit_dim,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    train_ds = torch.utils.data.TensorDataset(
        f_vit[train_idxs], f_max[train_idxs], labels[train_idxs])
    val_ds = torch.utils.data.TensorDataset(
        f_vit[val_idxs], f_max[val_idxs], labels[val_idxs])
    test_ds = torch.utils.data.TensorDataset(
        f_vit[test_idxs], f_max[test_idxs], labels[test_idxs])

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size)

    history = {'epoch': [], 'train_loss': [], 'val_accuracy': [], 'val_f1': []}
    best_val_acc = 0.0
    best_state = None
    t0 = time.time()

    for epoch in range(epochs):
        # ---- train ----
        model.train()
        total_loss, n_batch = 0.0, 0
        for bv, bm, by in train_loader:
            bv, bm, by = bv.to(device), bm.to(device), by.to(device)
            optimizer.zero_grad()
            logits, _, aux = model(bv, bm)
            loss = criterion(logits, by) + aux_loss_weight * aux
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batch += 1

        # ---- validate ----
        model.eval()
        vp, vr, vt = [], [], []
        with torch.no_grad():
            for bv, bm, by in val_loader:
                bv, bm = bv.to(device), bm.to(device)
                logits, _, _ = model(bv, bm)
                vp.extend(logits.argmax(1).cpu().numpy())
                vr.extend(torch.softmax(logits, 1).cpu().numpy())
                vt.extend(by.numpy())

        vm = evaluate(np.array(vt), np.array(vp), np.array(vr))
        avg_loss = total_loss / max(n_batch, 1)
        history['epoch'].append(epoch)
        history['train_loss'].append(avg_loss)
        history['val_accuracy'].append(vm['accuracy'])
        history['val_f1'].append(vm['f1'])

        if vm['accuracy'] > best_val_acc:
            best_val_acc = vm['accuracy']
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs} | Loss {avg_loss:.4f} | "
                  f"Val Acc {vm['accuracy']:.4f} | Val F1 {vm['f1']:.4f}")

    train_time = time.time() - t0

    # ---- test with best model ----
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    tp, tr_, tt, gate_out = [], [], [], []
    with torch.no_grad():
        for bv, bm, by in test_loader:
            bv, bm = bv.to(device), bm.to(device)
            logits, gi, _ = model(bv, bm)
            tp.extend(logits.argmax(1).cpu().numpy())
            tr_.extend(torch.softmax(logits, 1).cpu().numpy())
            tt.extend(by.numpy())
            gate_out.append(gi.detach().cpu())

    test_metrics = evaluate(np.array(tt), np.array(tp), np.array(tr_))

    return dict(
        test_metrics=test_metrics,
        history=pd.DataFrame(history),
        train_time_seconds=train_time,
        best_val_accuracy=best_val_acc,
        gate_type=gate_type,
        gate_outputs=torch.cat(gate_out, 0) if gate_out else None,
    )
