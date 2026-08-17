import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import structural_similarity as ssim

def compute_S_k(model, calib_features_clean, calib_features_aug, device):
    """
    Computes the Self-Consistency Score (S_k) for a lightweight model (Phase B).
    Since Phase B operates on pre-extracted features, we compute a "feature-level saliency" 
    proxy using gradients of the model's logits wrt the input features.
    
    Args:
        model: Lightweight PhaseBModel (proj + gate + head)
        calib_features_clean: Tuple of (f_vit_clean, f_max_clean)
        calib_features_aug: Tuple of (f_vit_aug, f_max_aug)
    """
    model.eval()
    scores = []
    
    f_vit_c, f_max_c = calib_features_clean
    f_vit_a, f_max_a = calib_features_aug
    
    # Use a small batch for calibration
    batch_size = min(32, f_vit_c.size(0))
    f_vit_c = f_vit_c[:batch_size].to(device)
    f_max_c = f_max_c[:batch_size].to(device)
    f_vit_a = f_vit_a[:batch_size].to(device)
    f_max_a = f_max_a[:batch_size].to(device)
    
    # Requires grad to compute saliency
    f_vit_c.requires_grad_()
    f_max_c.requires_grad_()
    f_vit_a.requires_grad_()
    f_max_a.requires_grad_()
    
    # Forward pass - Clean
    logits_c, _ = model(f_vit_c, f_max_c)
    max_scores_c, _ = torch.max(logits_c, dim=1)
    model.zero_grad()
    max_scores_c.sum().backward()
    
    sal_vit_c = f_vit_c.grad.abs().cpu().numpy()
    sal_max_c = f_max_c.grad.abs().cpu().numpy()
    
    # Forward pass - Augmented
    model.zero_grad()
    logits_a, _ = model(f_vit_a, f_max_a)
    max_scores_a, _ = torch.max(logits_a, dim=1)
    max_scores_a.sum().backward()
    
    sal_vit_a = f_vit_a.grad.abs().cpu().numpy()
    sal_max_a = f_max_a.grad.abs().cpu().numpy()
    
    # Compute SSIM between clean and augmented saliency maps per instance
    for i in range(batch_size):
        # We need to compute structural similarity. Since these are 1D vectors,
        # we reshape them to 2D pseudo-images or just use correlation. 
        # Using correlation coefficient as a proxy for SSIM on 1D feature vectors.
        v_c = np.concatenate([sal_vit_c[i], sal_max_c[i]])
        v_a = np.concatenate([sal_vit_a[i], sal_max_a[i]])
        
        # Normalize
        v_c = (v_c - v_c.min()) / (v_c.max() - v_c.min() + 1e-8)
        v_a = (v_a - v_a.min()) / (v_a.max() - v_a.min() + 1e-8)
        
        corr = np.corrcoef(v_c, v_a)[0, 1]
        if not np.isnan(corr):
            scores.append(corr)
            
    # S_k is the mean consistency score
    return float(np.mean(scores)) if len(scores) > 0 else 1.0

def compute_S_k_full_model(model, img_clean, img_aug, cam_extractor, device):
    """
    Computes S_k using full pixel-level GradCAM++ (for Phase C or analysis).
    """
    model.eval()
    scores = []
    
    img_clean = img_clean.to(device)
    img_aug = img_aug.to(device)
    
    for i in range(img_clean.size(0)):
        x_c = img_clean[i:i+1]
        x_a = img_aug[i:i+1]
        
        cam_c = cam_extractor(input_tensor=x_c)[0]
        cam_a = cam_extractor(input_tensor=x_a)[0]
        
        # Use SSIM for 2D maps
        score = ssim(cam_c, cam_a, data_range=1.0)
        scores.append(score)
        
    return float(np.mean(scores))
