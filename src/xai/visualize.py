"""Visualisation utilities for XAI analysis and paper figures.

Provides:
  - Multi-panel Grad-CAM++ visualisation (paper Fig. 8 style)
  - Expert usage bar chart per disease class
  - S_k trend plot across FL rounds
  - Convergence curves
  - Alpha × client-count accuracy heatmap
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # non-interactive backend for Kaggle
import matplotlib.pyplot as plt
from pytorch_grad_cam.utils.image import show_cam_on_image
from .gradcam import generate_cam


def _ensure_dir(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


# ------------------------------------------------------------------
# Grad-CAM panel
# ------------------------------------------------------------------
def visualize_cam_panel(cam_extractor, img_tensor, orig_image_np,
                        out_path, target_class=None, class_name=''):
    """3-panel Grad-CAM++ visualisation: Original | Heatmap | Overlay."""
    _ensure_dir(out_path)

    grayscale_cam = generate_cam(cam_extractor, img_tensor, target_class)
    overlay = show_cam_on_image(orig_image_np, grayscale_cam, use_rgb=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(orig_image_np)
    axes[0].set_title(f'Original\n({class_name})', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    im = axes[1].imshow(grayscale_cam, cmap='jet', vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM++ Heatmap', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    plt.suptitle(f'Grad-CAM++ — {class_name}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


# ------------------------------------------------------------------
# Expert usage per class
# ------------------------------------------------------------------
def plot_expert_usage(expert_probs_per_class, class_names, out_path,
                      num_experts=4):
    """Grouped bar chart of MoE expert probabilities per disease class."""
    _ensure_dir(out_path)

    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(class_names))
    width = 0.8 / num_experts
    colors = plt.cm.Set2(np.linspace(0, 1, num_experts))

    for e in range(num_experts):
        vals = [expert_probs_per_class[c][e] for c in class_names]
        offset = (e - num_experts / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=f'Expert {e + 1}', color=colors[e])

    ax.set_xlabel('Disease Class', fontsize=14)
    ax.set_ylabel('Mean Expert Probability', fontsize=14)
    ax.set_title('MoE Expert Usage Distribution per Disease Class',
                 fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=11)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()


# ------------------------------------------------------------------
# S_k over rounds
# ------------------------------------------------------------------
def plot_sk_over_rounds(sk_data, out_path):
    """Line plot of mean S_k over FL rounds.

    Args:
        sk_data: dict  strategy_name -> list of (round, mean_sk).
    """
    _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for idx, (strategy, data) in enumerate(sk_data.items()):
        rounds = [d[0] for d in data]
        sks = [d[1] for d in data]
        ax.plot(rounds, sks, marker='o', markersize=3, linewidth=2,
                label=strategy, color=colors[idx % len(colors)])

    ax.set_xlabel('FL Round', fontsize=14)
    ax.set_ylabel('Mean S_k', fontsize=14)
    ax.set_title('XAI Consistency Score Over FL Rounds',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(alpha=0.3); ax.set_ylim(0, 1)
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches='tight'); plt.close()


# ------------------------------------------------------------------
# Convergence curves
# ------------------------------------------------------------------
def plot_convergence(log_df, metric='accuracy', out_path='results/figures/convergence.png',
                     group_by='strategy'):
    """Plots metric over rounds grouped by strategy (or other column)."""
    _ensure_dir(out_path)
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    for idx, (name, grp) in enumerate(log_df.groupby(group_by)):
        ax.plot(grp['round'], grp[metric], marker='o', markersize=3,
                linewidth=2, label=name, color=colors[idx % len(colors)])

    ax.set_xlabel('FL Round', fontsize=14)
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=14)
    ax.set_title(f'{metric.replace("_", " ").title()} Over FL Rounds',
                 fontsize=16, fontweight='bold')
    ax.legend(fontsize=12); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches='tight'); plt.close()


# ------------------------------------------------------------------
# Accuracy heatmap  (alpha x num_clients)
# ------------------------------------------------------------------
def plot_alpha_heatmap(results_df, out_path='results/figures/alpha_heatmap.png'):
    """Heatmap of accuracy vs (alpha × num_clients)."""
    _ensure_dir(out_path)
    pivot = results_df.pivot_table(
        values='accuracy', index='num_clients', columns='alpha', aggfunc='mean')

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(pivot.values, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels([f'α={a}' for a in pivot.columns], fontsize=12)
    ax.set_yticklabels([f'K={k}' for k in pivot.index], fontsize=12)
    ax.set_xlabel('Dirichlet α', fontsize=14)
    ax.set_ylabel('Num Clients', fontsize=14)
    ax.set_title('Accuracy vs Non-IID × Clients', fontsize=16, fontweight='bold')

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(j, i, f'{pivot.values[i, j]:.3f}',
                    ha='center', va='center', fontsize=11, fontweight='bold')

    plt.colorbar(im, ax=ax, label='Accuracy')
    plt.tight_layout(); plt.savefig(out_path, dpi=300, bbox_inches='tight'); plt.close()
