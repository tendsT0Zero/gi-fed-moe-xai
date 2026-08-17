import matplotlib.pyplot as plt
import numpy as np
import os
from pytorch_grad_cam.utils.image import show_cam_on_image
from .gradcam import generate_cam

def visualize_and_save_cam_panel(model, cam_extractor, img_tensor, orig_image_np, out_path, target_class=None):
    """
    Generates a multi-method panel (replicates paper Fig. 8).
    Saves high resolution images as requested by the user.
    
    Args:
        orig_image_np: numpy array of the original image (H, W, C) scaled to [0, 1]
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    grayscale_cam = generate_cam(cam_extractor, img_tensor, target_class)
    visualization = show_cam_on_image(orig_image_np, grayscale_cam, use_rgb=True)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(orig_image_np)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(grayscale_cam, cmap='jet')
    axes[1].set_title('Grad-CAM++ Heatmap')
    axes[1].axis('off')
    
    axes[2].imshow(visualization)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.tight_layout()
    # High resolution output
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
