"""XAI Consistency Score (S_k) computation.

Phase B proxy:  gradient-based feature saliency  (fast, no backbone needed)
Phase C / analysis:  full pixel-level Grad-CAM++  (small sample, qualitative)
"""
import torch
import numpy as np


def compute_S_k(model, calib_features_clean, calib_features_aug, device,
                max_samples=64):
    """Self-consistency score for a Phase B lightweight model.

    Computes the Pearson correlation between the gradient-saliency maps
    of clean vs. augmented input features, averaged over calibration samples.
    Higher S_k  →  more stable explanations  →  more trustworthy client.

    Args:
        model:                LightweightPhaseBModel.
        calib_features_clean: (f_vit_clean, f_max_clean)  tensors.
        calib_features_aug:   (f_vit_aug,   f_max_aug)    tensors.
        device:               torch device.
        max_samples:          cap on calibration set size.

    Returns:
        float in [0, 1].
    """
    model.eval()

    f_vit_c, f_max_c = calib_features_clean
    f_vit_a, f_max_a = calib_features_aug

    n = min(max_samples, f_vit_c.size(0))
    batch_size = min(32, n)
    scores = []

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)

        # ---------- clean ----------
        vc = f_vit_c[start:end].clone().to(device).requires_grad_(True)
        mc = f_max_c[start:end].clone().to(device).requires_grad_(True)

        logits_c, _, _ = model(vc, mc)
        pred_cls = logits_c.argmax(dim=1)
        target_c = logits_c.gather(1, pred_cls.unsqueeze(1)).sum()

        model.zero_grad()
        target_c.backward()

        sal_c = torch.cat([vc.grad.abs(), mc.grad.abs()], dim=1).detach().cpu().numpy()

        # ---------- augmented ----------
        va = f_vit_a[start:end].clone().to(device).requires_grad_(True)
        ma = f_max_a[start:end].clone().to(device).requires_grad_(True)

        logits_a, _, _ = model(va, ma)
        target_a = logits_a.gather(1, pred_cls.unsqueeze(1)).sum()

        model.zero_grad()
        target_a.backward()

        sal_a = torch.cat([va.grad.abs(), ma.grad.abs()], dim=1).detach().cpu().numpy()

        # ---------- per-sample correlation ----------
        for i in range(end - start):
            sc = sal_c[i]
            sa = sal_a[i]

            sc_range = sc.max() - sc.min()
            sa_range = sa.max() - sa.min()
            if sc_range < 1e-10 or sa_range < 1e-10:
                continue

            sc = (sc - sc.min()) / sc_range
            sa = (sa - sa.min()) / sa_range

            corr = np.corrcoef(sc, sa)[0, 1]
            if not np.isnan(corr):
                scores.append((corr + 1.0) / 2.0)   # map [-1,1] → [0,1]

    return float(np.mean(scores)) if scores else 0.5


def compute_S_k_full_model(model, images_clean, images_aug,
                           cam_extractor, device):
    """S_k using pixel-level Grad-CAM++  (Phase C / Notebook 06).

    Uses normalised cross-correlation between CAM heatmaps as a
    lightweight SSIM proxy.
    """
    model.eval()
    scores = []

    for i in range(images_clean.size(0)):
        x_c = images_clean[i:i + 1].to(device)
        x_a = images_aug[i:i + 1].to(device)
        try:
            cam_c = cam_extractor(input_tensor=x_c)[0].flatten()
            cam_a = cam_extractor(input_tensor=x_a)[0].flatten()

            cr = cam_c.max() - cam_c.min()
            ar = cam_a.max() - cam_a.min()
            if cr < 1e-10 or ar < 1e-10:
                continue

            cam_c = (cam_c - cam_c.min()) / cr
            cam_a = (cam_a - cam_a.min()) / ar

            corr = np.corrcoef(cam_c, cam_a)[0, 1]
            if not np.isnan(corr):
                scores.append((corr + 1.0) / 2.0)
        except Exception:
            continue

    return float(np.mean(scores)) if scores else 0.5
