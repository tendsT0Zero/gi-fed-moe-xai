# Federated MoE-Gated Hybrid ViT–MaxViT with XAI-Weighted Aggregation
### Complete Research & Implementation Plan — Kaggle Free-Tier Edition

**Base paper:** Ganie, Dutta Pramanik & Zhao (2026), *A hybrid ViT-L/32–MaxViT-L architecture with adaptive gated fusion for multiclass gastrointestinal disease detection and multi-method post-hoc explainability*, Front. Endocrinol. 17:1869015.

**This work extends the base paper along three axes simultaneously:**
1. **Architecture** — scalar sigmoid gate → sparse Mixture-of-Experts (MoE) gate
2. **Systems** — centralized training → personalized federated learning (FedPer/FedBN-style)
3. **Trustworthiness** — plain FedAvg → XAI-consistency-weighted aggregation

**Compute constraint this plan is built around:** Kaggle free tier — ~30 GPU-hours/week (T4×2 or P100), ~9–12 hour session cap, no persistent local disk between sessions. Every design decision below is chosen so the *entire* study fits inside roughly one weekly quota with margin to spare.

---

## 0. Research Questions (RQs) — the spine of the project

| ID | Research Question | Primary metric(s) |
|---|---|---|
| RQ1 | Does MoE-based gating outperform the original scalar gate, centralized and federated? | Accuracy, F1, AUC, expert-usage entropy |
| RQ2 | Does personalizing the gate + classifier head (vs full FedAvg) improve performance under non-IID client distributions? | Accuracy vs Dirichlet α, per-client variance |
| RQ3 | Does XAI-consistency-weighted aggregation improve robustness when some clients have spurious/shortcut-biased local data? | Accuracy under bias injection, Grad-CAM IoU / focus on lesion vs artifact |
| RQ4 | What is the communication/computation cost of backbone-only FL vs full-model FL? | MB transferred/round, wall-clock/round |
| RQ5 | Does the global model's explanation quality (lesion focus) improve over FL rounds under XAI-weighted aggregation vs uniform FedAvg? | Mean Sₖ trend across rounds |
| RQ6 | How does the framework degrade as client count and non-IID-ness increase? | Accuracy vs (num_clients × α) grid |

Every notebook, table, and figure in this plan maps to exactly one of these — keep this table pinned.

---

## 1. Core Methodological Decision: Feature Caching

The single biggest cost driver in the naive version of this study is *large transformer backbones × many clients × many rounds × many configs*, multiplied together — that alone can exceed 100+ GPU-hours. The fix: **decouple the expensive backbone computation from the cheap FL experimentation.**

Since the research questions are about the **gate, personalization, and aggregation strategy** — not about re-learning mucosal texture features — freeze both backbones and extract their features **once**, for the whole dataset. Every FL experiment afterward trains only on cached 1024-dim vectors, which is orders of magnitude cheaper (seconds instead of hours per config).

This is not an ad-hoc hack — it formalizes the base paper's own **S1 fine-tuning strategy** (Section 9.4: "train head only, frozen backbones" → 94.72% accuracy vs 96.38% for full fine-tuning). You are using it as the default operating mode for the exploratory phase, then validating the gap with one full-fine-tuning run at the end. This is standard practice in FL-simulation research and should be stated explicitly in the paper (see Section 12).

**Three-phase structure:**
- **Phase A** (run once, ~1.5–2.5 GPU-hrs): extract and cache backbone features for the whole dataset, plus 2–3 augmented versions (needed for the XAI self-consistency score).
- **Phase B** (minutes to ~2 GPU-hrs total): all FL experiments — aggregation strategies, non-IID sweeps, bias-robustness — run entirely on cached features.
- **Phase C** (run once, ~3–5 GPU-hrs): take the single best configuration from Phase B and re-run it once with backbones unfrozen, to confirm conclusions hold under full fine-tuning.

---

## 2. Kaggle Project Structure

```
gi-fed-moe-xai/                          <- GitHub repo, cloned inside every Kaggle notebook
│
├── README.md
├── requirements.txt
├── config/
│   ├── base_config.yaml                 <- backbone dims, Df, lr, epochs
│   ├── fl_config.yaml                   <- num_clients, rounds, local_epochs, alpha grid
│   └── moe_config.yaml                  <- num_experts, top_k, aux_loss_weight
│
├── data/
│   ├── prepare_kvasir.py                <- download, resize 224x224, normalize (paper Eq. 1)
│   ├── partition_dirichlet.py           <- non-IID client split generator
│   └── splits/                          <- saved client_id -> image_id manifests (json)
│
├── src/
│   ├── models/
│   │   ├── vit_branch.py                <- ViT-L/32 feature extractor (used only in Phase A/C)
│   │   ├── maxvit_branch.py             <- MaxViT-L feature extractor (Phase A/C only)
│   │   ├── projection.py                <- shared latent projection
│   │   ├── gate_scalar.py               <- replication of original paper's gate (baseline)
│   │   ├── gate_moe.py                  <- NEW: sparse MoE router + experts
│   │   ├── classifier_head.py           <- LayerNorm -> Dropout -> Linear
│   │   └── hybrid_model.py              <- assembles branches + gate + head
│   │
│   ├── xai/
│   │   ├── gradcam.py                   <- Grad-CAM / Grad-CAM++ hooks
│   │   ├── consistency_score.py         <- computes S_k (Section 6)
│   │   └── visualize.py                 <- multi-method panel (replicates paper Fig. 8)
│   │
│   ├── federated/
│   │   ├── client.py                    <- local training loop, personalization logic
│   │   ├── server.py                    <- aggregation strategies
│   │   ├── partition_strategies.py      <- Dirichlet, quantity-skew, feature-skew non-IID
│   │   └── bias_injection.py            <- synthetic shortcut-bias client simulator (RQ3)
│   │
│   ├── train_centralized.py             <- reproduces base paper results (sanity check)
│   ├── train_federated.py               <- main FL training entrypoint (operates on cached features)
│   ├── evaluate.py                      <- accuracy/precision/recall/F1/specificity/AUC/CI
│   └── stats.py                         <- Friedman aligned-rank + Holm post-hoc
│
├── notebooks/                            <- what actually runs on Kaggle
│   ├── 01_data_prep_and_partition.ipynb
│   ├── 02_phase_a_feature_extraction.ipynb   <- one-time expensive backbone pass
│   ├── 03_centralized_sanity_check.ipynb     <- reproduce paper's 96.38% acc (small-scale)
│   ├── 04_phase_b_fl_experiments.ipynb       <- all aggregation strategies, gate ablation,
│   │                                            alpha sweep, bias-injection — all on cached features
│   ├── 05_phase_c_finetune_validation.ipynb  <- one full-backbone FL run, best config only
│   ├── 06_xai_analysis.ipynb                 <- Grad-CAM panels, expert usage, Sk trend
│   └── 07_statistical_validation.ipynb       <- Friedman/Holm, CI tables
│
├── results/
│   ├── logs/                            <- per-round CSV logs
│   ├── figures/                         <- exported PNG/SVG for the paper
│   └── tables/                          <- exported CSV -> LaTeX/Word tables
│
└── paper/
    ├── figures_final/
    ├── tables_final/
    └── draft_sections/                  <- one .md per paper section, written as results land
```

**Kaggle-specific notes**
- Use a **private Kaggle Dataset** to store `data/splits/`, cached features (`kvasir_features_cache*.npz`), and `results/logs/` between sessions — notebook working directories do not persist.
- Attach the Kvasir dataset via Kaggle's dataset picker (`meetnagadia/kvasir-dataset`).
- Use `torch.cuda.amp` (mixed precision) for Phase A and Phase C.

---

## 3. Environment Setup

`requirements.txt`
```
torch>=2.2
torchvision
timm==0.9.16              # ViT-L/32 and MaxViT-L pretrained backbones
pytorch-grad-cam==1.5.0   # Grad-CAM / Grad-CAM++ / SmoothGrad / Occlusion
captum==0.7.0             # Integrated Gradients (cross-check)
scikit-learn
scipy                     # Friedman test
scikit-posthocs           # Holm-adjusted post-hoc
pandas
numpy
pyyaml
tqdm
matplotlib
seaborn
```

`config/base_config.yaml`
```yaml
image_size: 224
patch_size: 32
vit_backbone: vit_large_patch32_224.orig_in21k
maxvit_backbone: maxvit_large_tf_224.in21k
fusion_dim: 1024
dropout: 0.3
optimizer: adam
lr: 0.001
loss: cross_entropy
batch_size: 32
label_smoothing: 0.05
```

`config/fl_config.yaml`
```yaml
num_clients: [5, 10, 20]
dirichlet_alpha: [0.1, 0.5, 1.0, 10.0]   # 0.1 = extreme non-IID, 10.0 ~ IID
rounds_phase_b: 40                        # cheap, cached-feature rounds
rounds_phase_c: 15                        # expensive, full-fine-tune rounds
local_epochs: 2
client_fraction_per_round: 1.0
aggregation: [fedavg, fedprox, fedbn, fedper, xai_weighted]
fedprox_mu: 0.01
```

`config/moe_config.yaml`
```yaml
num_experts: 4
top_k: 2
expert_hidden_dim: 512
aux_loss_weight: 0.01     # load-balancing loss coefficient
```

---

## 4. Dataset Preparation & Non-IID Partitioning

### 4.1 Preprocessing (replicate base paper Section 3.2 exactly, for a fair comparison)
- Resize to 224×224, bicubic interpolation
- Normalize with ImageNet mean/std (paper Eq. 1)
- Same augmentation protocol: horizontal flip (p=0.5), rotation ±15°, affine translation ≤10%, scale 0.9–1.1, mild Gaussian noise/blur
- Same 70:10:20 split for the centralized sanity-check run (Notebook 03)

### 4.2 Non-IID client partitioning
Implement two strategies (a third is a stretch goal):

1. **Label-skew via Dirichlet** — for each class, draw a proportion vector from `Dir(α)` over clients. Low α (0.1) → each client dominated by 1–2 classes. Standard FL non-IID benchmark protocol.
2. **Quantity skew** — keep label distribution roughly equal, vary `n_k` per client by a log-normal factor, simulating hospitals of different sizes.
3. *(Stretch)* **Feature/acquisition skew** — different color-jitter/illumination per client, simulating different endoscope brands — apply only if Tier 1–3 experiments finish with quota to spare.

```python
# data/partition_dirichlet.py
import numpy as np

def dirichlet_partition(labels, num_clients, alpha, seed=42):
    rng = np.random.default_rng(seed)
    n_classes = labels.max() + 1
    client_idxs = [[] for _ in range(num_clients)]
    for c in range(n_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(alpha * np.ones(num_clients))
        splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, idx_split in enumerate(np.split(idx_c, splits)):
            client_idxs[client_id].extend(idx_split.tolist())
    return client_idxs
```

Save manifests to `data/splits/alpha_{α}_clients_{K}.json` so every notebook uses identical splits.

---

## 5. Model Implementation

### 5.1 Phase A: feature extraction (backbones touched only here and in Phase C)

```python
# notebooks/02_phase_a_feature_extraction.ipynb (core cell)
import torch, timm, numpy as np

vit = timm.create_model("vit_large_patch32_224.orig_in21k", pretrained=True, num_classes=0).eval().cuda()
maxvit = timm.create_model("maxvit_large_tf_224.in21k", pretrained=True, num_classes=0).eval().cuda()

@torch.no_grad()
def extract_all(loader):
    feats_vit, feats_max, labels, ids = [], [], [], []
    for x, y, img_id in loader:
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            fv = vit(x).float().cpu()
            fm = maxvit(x).float().cpu()
        feats_vit.append(fv); feats_max.append(fm)
        labels.append(y); ids.extend(img_id)
    return torch.cat(feats_vit), torch.cat(feats_max), torch.cat(labels), ids

fv, fm, y, ids = extract_all(full_kvasir_loader)   # batch_size=64, no augmentation
np.savez("kvasir_features_cache.npz",
         f_vit=fv.numpy(), f_maxvit=fm.numpy(), labels=y.numpy(), image_ids=np.array(ids))

# also run 2-3 augmented passes and save kvasir_features_augmented_v{1,2,3}.npz
# these are needed for the XAI self-consistency score (Section 6)
```

Upload the resulting `.npz` files (a few hundred MB total) as a private Kaggle Dataset.

### 5.2 Projection layer (shared, trained inside Phase B/C)

```python
class Projection(nn.Module):
    def __init__(self, in_dim, out_dim=1024):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.proj(x)
```

### 5.3 Scalar gate — replication of base paper Eq. 6–7 (baseline for RQ1)

```python
class ScalarGate(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2*dim, dim), nn.GELU(), nn.Linear(dim, 1))
    def forward(self, f_vit, f_max):
        g = torch.sigmoid(self.mlp(torch.cat([f_vit, f_max], dim=-1)))
        return g * f_vit + (1 - g) * f_max, g
```

### 5.4 MoE gate — NEW architectural contribution

```python
class MoEGate(nn.Module):
    def __init__(self, dim, num_experts=4, top_k=2, hidden=512):
        super().__init__()
        self.num_experts, self.top_k = num_experts, top_k
        self.router = nn.Linear(2*dim, num_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(2*dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
            for _ in range(num_experts)
        ])

    def forward(self, f_vit, f_max):
        x = torch.cat([f_vit, f_max], dim=-1)
        logits = self.router(x)
        topk_val, topk_idx = logits.topk(self.top_k, dim=-1)
        weights = torch.softmax(topk_val, dim=-1)

        out = torch.zeros(x.size(0), f_vit.size(-1), device=x.device)
        for slot in range(self.top_k):
            idx = topk_idx[:, slot]
            w = weights[:, slot].unsqueeze(-1)
            for e in range(self.num_experts):
                mask = (idx == e)
                if mask.any():
                    out[mask] += w[mask] * self.experts[e](x[mask])

        probs = torch.softmax(logits, dim=-1)
        importance = probs.mean(dim=0)
        aux_loss = self.num_experts * (importance * importance).sum()   # load-balancing loss
        return out, probs, aux_loss
```

### 5.5 Personalized vs shared modules

```python
SHARED_MODULES = ["proj_vit", "proj_max"]          # + backbones, only relevant in Phase C
LOCAL_MODULES  = ["gate", "classifier_head"]        # never leave the client
```

Because Phase B trains only projection + gate + head (all small MLPs on cached 1024-dim vectors), an entire local training epoch for one client takes a fraction of a second — this is what makes the full experiment grid affordable.

---

## 6. XAI Consistency Score (Sₖ)

Two variants — implement both, use (b) as the default since it needs no extra annotation:

**(a) Weak-supervision variant** (if using Kvasir-SEG polyp masks, lesion classes only):
```
S_k = mean_i [ IoU( GradCAM++(x_i), mask_i ) ]
```

**(b) Self-consistency variant** (default — uses the augmented feature caches from Phase A):
```
S_k = mean_i [ SSIM( GradCAM++(x_i), GradCAM++(augment(x_i)) ) ]
```

This directly operationalizes the base paper's own stated concern (Section 11 Limitations): *"gating mechanisms... may be sensitive to distribution shifts."* A client whose model produces stable, non-noisy activation maps under mild augmentation gets a higher score.

```python
# src/xai/consistency_score.py
def compute_S_k(model, calib_features_clean, calib_features_aug, cam_extractor, device):
    scores = []
    for feat_clean, feat_aug in zip(calib_features_clean, calib_features_aug):
        cam1 = cam_extractor(model, feat_clean)
        cam2 = cam_extractor(model, feat_aug)
        scores.append(ssim_batch(cam1, cam2))
    return float(np.mean(scores))
```

**Note:** since Phase B never touches the backbone, Grad-CAM computation for Sₖ during Phase B uses a lightweight proxy — gradient of the loss w.r.t. the cached feature vector itself (a "feature-level saliency," not a pixel-level heatmap). Full pixel-level Grad-CAM++ panels (for the paper's qualitative figure) are generated separately in Notebook 06, on a small sample (~20–30 images), using the full backbone — cheap because it's a small, one-off batch.

---

## 7. Federated Aggregation Strategies

| Strategy | What's aggregated | Weighting |
|---|---|---|
| FedAvg | full model (proj + gate + head, since Phase B has no separate backbone) | `n_k / N` |
| FedProx | full model + proximal term in local loss | `n_k / N` |
| FedBN | everything except normalization-layer stats | `n_k / N` |
| FedPer | projection only; gate+head always local | `n_k / N` |
| **XAI-weighted (proposed)** | projection only; gate+head always local | `(n_k · S_k) / Σ_j(n_j · S_j)` |

```python
# src/federated/server.py
def aggregate(client_states, client_weights, shared_keys):
    global_state = {}
    for key in shared_keys:
        stacked = torch.stack([w * cs[key].float() for cs, w in zip(client_states, client_weights)])
        global_state[key] = stacked.sum(dim=0)
    return global_state

def xai_weights(n_k_list, S_k_list):
    raw = np.array(n_k_list) * np.array(S_k_list)
    return (raw / raw.sum()).tolist()
```

**Main Phase B training loop (operates on cached features, fast):**

```python
# src/train_federated.py
global_state = init_shared_state()
for rnd in range(cfg.rounds_phase_b):
    client_states, ns, Sks = [], [], []
    for k in range(cfg.num_clients):
        local_model = build_lightweight_model()          # proj + gate + head only
        load_shared(local_model, global_state)
        load_local(local_model, client_ckpt[k])
        local_model = local_train(local_model, client_cached_features[k], epochs=cfg.local_epochs)
        S_k = compute_S_k(local_model, calib_feat_clean[k], calib_feat_aug[k], cam_proxy, device)
        client_states.append(extract_shared_state(local_model))
        ns.append(len(client_cached_features[k])); Sks.append(S_k)
        save_local(local_model, client_ckpt[k])
        log_round(rnd, k, S_k, local_val_metrics)

    weights = xai_weights(ns, Sks) if cfg.aggregation == "xai_weighted" else [n/sum(ns) for n in ns]
    global_state = aggregate(client_states, weights, SHARED_KEYS)
    evaluate_global(global_state, held_out_test_features)   # log every round, needed for RQ5
```

**Phase C loop** is identical in structure but swaps `client_cached_features[k]` for a real `DataLoader` over raw images, unfreezes the last 25% of both backbones (matching the paper's best-performing S2 strategy), and runs far fewer rounds/clients (see Section 9).

---

## 8. Compute Budget (fits inside ~1 weekly quota reset)

| Phase | What | GPU-hours |
|---|---|---|
| A | One-time feature + augmented-feature extraction | 1.5–2.5 |
| B1 | Baseline comparison (5 aggregation strategies × 1 seed) | 0.3–0.5 |
| B2 | Full ablation (gate type × personalization × aggregation) | 0.5–1.0 |
| B3 | α × client-count sensitivity grid (12 configs × 5 seeds) | 1.5–2.5 |
| B4 | Bias-injection robustness (RQ3) | 0.3–0.5 |
| B5 | Statistical validation over all B-phase logs | ~0 (CPU only) |
| C | One full fine-tuning validation run, best config only | 3–5 |
| — | XAI Grad-CAM panels on small sample | 0.3–0.5 |
| — | Buffer / re-runs / debugging | 4–6 |
| **Total** | | **≈ 12–18 GPU-hours** |

This comfortably fits inside the 30-hour weekly free-tier quota, with margin for mistakes.

---

## 9. Tiered Experiment Priority (fallback ordering if quota gets tight)

**Tier 1 — Must have (~3–4 GPU-hrs)**
- Phase A feature extraction
- FedAvg vs FedPer vs XAI-weighted comparison
- Scalar-gate vs MoE-gate ablation
- One α (0.1, hardest case) × one client count (10)
- Statistical test on this reduced comparison

**Tier 2 — Should have (~4–6 GPU-hrs more)**
- Full α sweep (0.1/0.5/1.0/10.0) at fixed client count
- Bias-injection robustness experiment (strongest differentiator vs plain FedPer — prioritize over client-count sweep if forced to choose)
- FedProx and FedBN added back as full baselines

**Tier 3 — Nice to have (~4–6 GPU-hrs more)**
- Client-count sweep (5/10/20)
- 5-seed repetition per config for a fully rigorous Friedman test
- Phase C full fine-tuning validation

**Tier 4 — Stretch (only if quota allows)**
- Feature/acquisition-skew partitioning
- Alternative backbone sizes for comparison

---

## 10. Session & Checkpoint Management

Free sessions terminate after ~9–12 hours with no persistent local disk. Structure everything so a killed session loses at most a few minutes:

1. After every round (or every N rounds), write `results/logs/round_{r}.csv`, `checkpoints/global_state_round_{r}.pt`, and per-client local checkpoints.
2. Push checkpoints to a Kaggle Dataset via the Kaggle API (`kaggle datasets version -p checkpoints/ -m "round {r}"`) every 10–20 rounds, or at minimum before a session ends.
3. Every notebook's first cell checks for an existing checkpoint dataset and resumes from the latest round.
4. Because Phase B is cheap, a full α×client-count sweep will likely finish inside a single session — reserve rigorous checkpointing effort for **Phase C**, where losing progress actually costs GPU-hours.

```python
def checkpoint(round_num, global_state, client_states, log_df):
    torch.save(global_state, f"checkpoints/global_round_{round_num}.pt")
    for k, cs in enumerate(client_states):
        torch.save(cs, f"checkpoints/client_{k}_round_{round_num}.pt")
    log_df.to_csv(f"results/logs/log_round_{round_num}.csv", index=False)
    # then, outside Python: !kaggle datasets version -p checkpoints/ -m "round {round_num}"
```

---

## 11. What to Extract From Each Experiment (maps to paper figures/tables)

| Notebook | RQ | Output artifact | Paper location |
|---|---|---|---|
| 03_centralized_sanity_check | — | Accuracy/F1/AUC vs base paper's 96.38%/95.88%/99.36% | Results §1 "Reproduction" table |
| 04_phase_b (baseline comparison) | RQ2, RQ4 | Table: FedAvg/FedProx/FedBN/FedPer/proposed × (acc, F1, comm MB/round) | Results §2 main comparison table |
| 04_phase_b (gate ablation) | RQ1 | Ablation table: scalar-gate vs MoE-gate, shared-head vs personalized, FedAvg-agg vs XAI-weighted-agg | Results §3 Ablation |
| 04_phase_b (α/client sweep) | RQ2, RQ6 | Heatmap: accuracy vs (α × num_clients); line plot: personalized vs non-personalized gap vs α | Results §4, Discussion |
| 04_phase_b (bias injection) | RQ3 | Bar chart: accuracy on bias-injected test set, FedAvg vs XAI-weighted; Grad-CAM panel showing shortcut vs lesion focus | Results §5, key selling-point figure |
| 05_phase_c | RQ1–RQ3 (validation) | Table confirming Phase B rankings hold under full fine-tuning | Results §6 "Fine-tuning validation" |
| 06_xai_analysis | RQ1, RQ5 | Expert-usage histogram per disease class; Sₖ-over-rounds line plot; multi-method Grad-CAM panel (paper Fig. 8 style) | Results §7, Discussion (interpretability) |
| 07_statistical_validation | all | Friedman aligned-rank statistic + p-value; Holm-adjusted pairwise table | Results §8 Statistical validation |

**Log schema for every CSV row (mechanical export to paper tables):**
```
round, client_id, alpha, num_clients, aggregation_strategy, gate_type,
accuracy, precision, recall, f1, specificity, auc, S_k, comm_mb, wall_clock_s
```

---

## 12. Paper Writing Structure

**Suggested title:** *Personalized Federated Learning with Mixture-of-Experts Gating and Explainability-Weighted Aggregation for Multiclass Gastrointestinal Disease Detection*

1. **Introduction** — motivate with base paper's stated limitations (single-center, no external validation, gate stability under distribution shift, high compute cost); state 3 contributions matching the 3 architectural axes.

2. **Related Work** — FL in medical imaging; MoE in vision transformers; explainability-guided training/aggregation (state clearly: using an XAI signal as an *aggregation weight*, rather than only a post-hoc visualization, is the novelty gap).

3. **Methodology**
   - 3.1 Base hybrid architecture (briefly restate base paper's Eq. 2–8, cite it)
   - 3.2 MoE gate formulation
   - 3.3 Federated personalization scheme (shared vs local modules, formal notation)
   - 3.4 XAI consistency score and weighted aggregation
   - 3.5 Non-IID partitioning protocol
   - 3.6 **Feature-caching methodology** (state explicitly, framed as a design choice — see boxed paragraph below)
   - Include the architecture diagram and FL pipeline diagram

4. **Experimental Setup** — dataset (Kvasir, same as base paper); hyperparameters table; baselines (centralized reproduction, FedAvg, FedProx, FedBN, FedPer); non-IID protocol, client counts, seeds.

5. **Results**
   - 5.1 Centralized reproduction (sanity check vs base paper numbers)
   - 5.2 FL baseline comparison (accuracy/F1/AUC/specificity + communication cost)
   - 5.3 Ablation study (gate type × personalization × aggregation strategy)
   - 5.4 Non-IID sensitivity (α sweep, client-count sweep)
   - 5.5 Robustness under shortcut bias (RQ3 headline result)
   - 5.6 Fine-tuning validation (Phase C — confirms Phase B conclusions hold)
   - 5.7 Explainability analysis (Grad-CAM panels, expert usage, Sₖ-over-rounds)
   - 5.8 Statistical validation (Friedman + Holm, CI table)

6. **Discussion** — why MoE does or doesn't beat scalar gate (report honestly either way); why XAI-weighted aggregation helps most exactly when clients are biased (strongest differentiator vs plain FedPer); compute/communication trade-off (be explicit this is the cost of the gain).

7. **Limitations and Future Work** — simulated (not real multi-institution) federation; Sₖ self-consistency proxy vs true lesion-mask IoU; cross-silo vs cross-device settings not both tested; feature-caching approach validated only on the single best configuration.

8. **Conclusion**

**Paragraph to include verbatim (adapted) in Section 3.6**, so the feature-caching design reads as a methodological decision rather than an unexplained shortcut:

> *"To make extensive federated simulation tractable, the ViT-L/32 and MaxViT-L backbones were frozen and features pre-extracted once per image, following the head-only fine-tuning strategy (S1) validated in [base paper]. All federated learning experiments — aggregation strategy comparison, non-IID sensitivity analysis, and bias-robustness testing — were conducted on these cached representations. A single validation experiment with the backbones unfrozen confirms that the relative ranking of aggregation strategies is preserved under full fine-tuning, at the cost of an absolute accuracy gap consistent with [base paper]'s own S1-vs-S2 comparison (94.72% vs 96.38%)."*

---

## 13. One-Week Realistic Schedule

| Day | Task | GPU time |
|---|---|---|
| Mon | Data prep, Dirichlet partitioning, Phase A feature extraction | ~2 hrs |
| Tue | Phase B: baseline comparison + gate ablation (Tier 1) | ~1 hr |
| Wed | Phase B: α sweep + bias-injection (Tier 2) | ~1.5 hrs |
| Thu | Phase B: client-count sweep + seed repetition (Tier 3, if time allows) | ~1.5 hrs |
| Fri | Phase C: one full fine-tuning validation run | ~4 hrs |
| Sat | XAI analysis notebook (Grad-CAM panels, expert usage) | ~1 hr |
| Sun | Statistical validation, figure/table export, buffer for re-runs | ~1–2 hrs |

**Total ≈ 12–14 GPU-hours in one week** — comfortably inside the 30-hour weekly free-tier quota.

---

## Appendix A — Bias Injection Protocol (RQ3, Notebook 04 sub-section)

1. Pick 1–2 out of K clients as "biased."
2. For their local training images only, embed a small, consistent, class-correlated visual marker (e.g., a colored corner patch correlated with `Dyed-lifted-polyps` vs `Polyps`) — a synthetic proxy for real-world artifacts like scope-brand watermarks or dye-tone shifts. Since Phase B operates on cached features, this marker must be injected **before** Phase A feature extraction for the biased clients' images (i.e., extract a separate feature cache for the biased-image variants).
3. Train under FedAvg vs XAI-weighted aggregation.
4. Evaluate the **global** model on a clean (marker-free) held-out test set — a global model that absorbed the shortcut shows a measurable accuracy drop on the affected classes, and its Grad-CAM++ maps (computed in the small full-backbone pass, Notebook 06) show activation on the corner-patch region instead of the lesion.
5. Expected story: "XAI-weighted aggregation down-weighted the biased client (low Sₖ, since its explanation maps were inconsistent/off-lesion), which is exactly the desired behavior."

## Appendix B — Minimal `evaluate.py` metric set (kept identical to base paper for comparability)

```python
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              roc_auc_score, confusion_matrix)

def evaluate(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro")
    auc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    cm = confusion_matrix(y_true, y_pred)
    tn_fp_fn_tp_per_class = per_class_specificity(cm)
    return dict(accuracy=acc, precision=p, recall=r, f1=f1, auc=auc, confusion_matrix=cm)
```