"""Phase B Federated Learning on cached features.

Supports all 5 aggregation strategies, gate-type ablation,
bias injection (RQ3), checkpointing, and per-round logging.
"""
import time, os, json
import torch
import numpy as np
import pandas as pd

from src.models.hybrid_model import LightweightPhaseBModel
from src.federated.server import (get_shared_keys, aggregate,
                                   xai_weights, standard_weights,
                                   compute_comm_cost_mb)
from src.federated.client import local_train, load_shared, extract_shared_state
from src.xai.consistency_score import compute_S_k
from src.evaluate import evaluate


def run_fl_experiment(
    # --- data ---
    f_vit_all, f_max_all, labels_all,
    f_vit_aug_all, f_max_aug_all,
    client_idxs,
    test_idxs,
    # --- experiment config ---
    strategy='xai_weighted',
    gate_type='moe',
    num_rounds=40,
    local_epochs=2,
    lr=0.001,
    batch_size=32,
    fedprox_mu=0.01,
    aux_loss_weight=0.01,
    label_smoothing=0.05,
    fusion_dim=1024,
    num_experts=4,
    top_k=2,
    expert_hidden=512,
    num_classes=8,
    dropout=0.3,
    device='cuda',
    # --- checkpointing ---
    checkpoint_dir=None,
    resume_round=0,
    # --- bias injection (RQ3) ---
    biased_client_ids=None,
    biased_f_vit=None,
    biased_f_max=None,
    # --- misc ---
    seed=42,
    verbose=True,
    alpha=None,
    num_clients_config=None,
    experiment_tag='',
):
    """Runs one FL experiment on cached features.

    Returns:
        pd.DataFrame with one row per round containing all logged metrics.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    vit_dim = f_vit_all.shape[1]
    maxvit_dim = f_max_all.shape[1]

    # Remove global-test indices from every client
    test_set = set(test_idxs)
    train_client_idxs = [[i for i in idxs if i not in test_set]
                          for idxs in client_idxs]
    num_clients = len(train_client_idxs)
    if biased_client_ids is None:
        biased_client_ids = []

    # ---------- model init ----------
    def _make_model():
        return LightweightPhaseBModel(
            num_classes=num_classes, gate_type=gate_type,
            fusion_dim=fusion_dim, dropout=dropout,
            num_experts=num_experts, top_k=top_k, expert_hidden=expert_hidden,
            vit_dim=vit_dim, maxvit_dim=maxvit_dim)

    global_model = _make_model().to(device)
    shared_keys = get_shared_keys(global_model.state_dict(), strategy)
    global_state = extract_shared_state(global_model, shared_keys)

    # Per-client persistent local states (for FedPer / xai_weighted)
    client_local_states = [None] * num_clients

    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)

    # Resume
    if resume_round > 0 and checkpoint_dir:
        ckpt = os.path.join(checkpoint_dir, f'global_round_{resume_round}.pt')
        if os.path.exists(ckpt):
            global_state = torch.load(ckpt, weights_only=True)
            if verbose:
                print(f"Resumed from round {resume_round}")

    # Prepare test data on device
    test_f_vit = f_vit_all[test_idxs].to(device)
    test_f_max = f_max_all[test_idxs].to(device)
    test_labels = labels_all[test_idxs].numpy()

    all_logs = []

    for rnd in range(resume_round, num_rounds):
        t0 = time.time()
        client_states, ns, Sks = [], [], []

        for k in range(num_clients):
            idxs = train_client_idxs[k]
            if not idxs:
                continue

            # Select clean or biased features
            if k in biased_client_ids and biased_f_vit is not None:
                c_vit = biased_f_vit[idxs]
                c_max = biased_f_max[idxs]
            else:
                c_vit = f_vit_all[idxs]
                c_max = f_max_all[idxs]

            c_lab = labels_all[idxs]
            a_vit = f_vit_aug_all[idxs]
            a_max = f_max_aug_all[idxs]

            # Build local model
            local_model = _make_model()
            local_model = load_shared(local_model, global_state, shared_keys)

            # Restore local state (personalization)
            if client_local_states[k] is not None:
                loc_keys = [key for key in local_model.state_dict()
                            if key not in shared_keys]
                st = local_model.state_dict()
                for key in loc_keys:
                    if key in client_local_states[k]:
                        st[key] = client_local_states[k][key].clone()
                local_model.load_state_dict(st)

            # Local training
            local_model, _wc = local_train(
                local_model, c_vit, c_max, c_lab,
                epochs=local_epochs, lr=lr, batch_size=batch_size,
                device=device, strategy=strategy,
                global_model_state=(global_state
                                    if strategy == 'fedprox' else None),
                mu=fedprox_mu, aux_loss_weight=aux_loss_weight,
                label_smoothing=label_smoothing)

            # S_k
            S_k = compute_S_k(local_model,
                              (c_vit, c_max), (a_vit, a_max), device)

            client_states.append(extract_shared_state(local_model, shared_keys))

            # Save local state
            loc_keys = [key for key in local_model.state_dict()
                        if key not in shared_keys]
            client_local_states[k] = {
                key: local_model.state_dict()[key].clone().cpu()
                for key in loc_keys}

            ns.append(len(idxs))
            Sks.append(S_k)

        if not client_states:
            continue

        # Aggregation
        weights = (xai_weights(ns, Sks) if strategy == 'xai_weighted'
                   else standard_weights(ns))
        global_state = aggregate(client_states, weights, shared_keys)
        comm_mb = compute_comm_cost_mb(global_state)

        # ----- Evaluate: weighted ensemble of client models -----
        all_client_probs = []
        all_client_weights = []

        for k in range(num_clients):
            if not train_client_idxs[k]:
                continue
            ev = _make_model().to(device)
            ev = load_shared(ev, global_state, shared_keys)
            if client_local_states[k] is not None:
                st = ev.state_dict()
                for key, val in client_local_states[k].items():
                    if key in st:
                        st[key] = val.clone()
                ev.load_state_dict(st)
            ev.eval()

            probs_list = []
            with torch.no_grad():
                for i in range(0, len(test_idxs), batch_size):
                    j = min(i + batch_size, len(test_idxs))
                    logits, _, _ = ev(test_f_vit[i:j], test_f_max[i:j])
                    probs_list.append(torch.softmax(logits, 1).cpu().numpy())

            all_client_probs.append(np.concatenate(probs_list, axis=0))
            all_client_weights.append(len(train_client_idxs[k]))

        total_w = sum(all_client_weights)
        avg_probs = sum(w / total_w * p
                        for w, p in zip(all_client_weights, all_client_probs))
        avg_preds = avg_probs.argmax(axis=1)
        metrics = evaluate(test_labels, avg_preds, avg_probs)

        round_time = time.time() - t0

        log = dict(
            round=rnd,
            num_clients=num_clients,
            alpha=alpha,
            strategy=strategy,
            gate_type=gate_type,
            accuracy=metrics['accuracy'],
            precision=metrics['precision'],
            recall=metrics['recall'],
            f1=metrics['f1'],
            auc=metrics['auc'],
            specificity=metrics['specificity'],
            mean_S_k=float(np.mean(Sks)),
            comm_mb=comm_mb,
            wall_clock_s=round_time,
            experiment_tag=experiment_tag,
        )
        all_logs.append(log)

        if verbose:
            print(f"[{experiment_tag}] R{rnd + 1}/{num_rounds} "
                  f"Acc={metrics['accuracy']:.4f} F1={metrics['f1']:.4f} "
                  f"S_k={log['mean_S_k']:.4f} {round_time:.1f}s")

        # Checkpoint
        if checkpoint_dir and (rnd + 1) % 10 == 0:
            torch.save(global_state,
                       os.path.join(checkpoint_dir,
                                    f'global_round_{rnd + 1}.pt'))

    return pd.DataFrame(all_logs)
