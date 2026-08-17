import torch
from pytorch_grad_cam import GradCAMPlusPlus, GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

class HybridModelWrapper(torch.nn.Module):
    """
    Wrapper required for pytorch-grad-cam to work with models that return multiple outputs
    (our HybridModel returns logits, gate_info, aux_loss).
    """
    def __init__(self, model):
        super(HybridModelWrapper, self).__init__()
        self.model = model
        
    def forward(self, x):
        logits, _, _ = self.model(x)
        return logits

def get_cam_extractor(model, target_layers, use_plus_plus=True):
    """
    Initializes GradCAM or GradCAM++ for the given model and target layers.
    """
    wrapped_model = HybridModelWrapper(model)
    cam_class = GradCAMPlusPlus if use_plus_plus else GradCAM
    
    # Enable gradient computation for target layers if they are frozen
    for layer in target_layers:
        for param in layer.parameters():
            param.requires_grad = True

    cam = cam_class(model=wrapped_model, target_layers=target_layers)
    return cam

def generate_cam(cam_extractor, input_tensor, target_class=None):
    """
    Generates CAM map for a given input tensor.
    If target_class is None, uses the highest scoring category.
    """
    targets = [ClassifierOutputTarget(target_class)] if target_class is not None else None
    
    # You can also pass aug_smooth=True and eigen_smooth=True for better visuals
    grayscale_cam = cam_extractor(input_tensor=input_tensor, targets=targets)
    
    # In this usage, we usually do batch_size=1
    return grayscale_cam[0, :]
