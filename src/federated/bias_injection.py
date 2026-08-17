"""Synthetic shortcut-bias injection for RQ3 experiment.

Protocol (Appendix A of research plan):
  1. Pick 1-2 clients as 'biased'.
  2. For their images, embed a class-correlated coloured corner patch
     (e.g. red for 'dyed-lifted-polyps', blue for 'polyps').
  3. This shortcut is applied BEFORE Phase A feature extraction,
     producing a separate biased feature cache.
  4. Evaluation always uses the clean (marker-free) test set.
"""
import numpy as np
from PIL import Image, ImageDraw


# Class-correlated marker colours (RGB)
BIAS_MARKERS = {
    'dyed-lifted-polyps': (255, 0, 0),    # Red
    'polyps':             (0, 0, 255),     # Blue
}


def add_shortcut_marker_pil(image, marker_color, marker_size=20,
                            position='top_left'):
    """Adds a solid-colour rectangle to a PIL image.

    Args:
        image:        PIL Image (RGB).
        marker_color: (R, G, B) tuple.
        marker_size:  Side length of the square marker in pixels.
        position:     Corner to place the marker.

    Returns:
        Modified PIL Image (copy).
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    w, h = img.size

    positions = {
        'top_left':     (0, 0, marker_size, marker_size),
        'top_right':    (w - marker_size, 0, w, marker_size),
        'bottom_left':  (0, h - marker_size, marker_size, h),
        'bottom_right': (w - marker_size, h - marker_size, w, h),
    }
    draw.rectangle(positions.get(position, positions['top_left']),
                   fill=marker_color)
    return img


def should_add_bias(class_name, bias_markers=None):
    """Check if a class should receive a bias marker."""
    if bias_markers is None:
        bias_markers = BIAS_MARKERS
    return class_name in bias_markers


def get_marker_color(class_name, bias_markers=None):
    """Return the marker colour for a biased class, or None."""
    if bias_markers is None:
        bias_markers = BIAS_MARKERS
    return bias_markers.get(class_name, None)


def create_biased_dataset_transform(dataset, bias_markers=None, marker_size=20):
    """Creates a wrapper dataset whose images have bias markers injected
    for the affected classes.  Other classes are returned unchanged.

    This is used in Phase A to produce a separate biased feature cache.

    Args:
        dataset:      KvasirDataset instance (already loaded).
        bias_markers: dict mapping class_name -> (R,G,B).
        marker_size:  Marker side length.

    Returns:
        A modified dataset whose __getitem__ applies the marker
        before the existing transform.
    """
    if bias_markers is None:
        bias_markers = BIAS_MARKERS

    import copy
    from torchvision import transforms

    class BiasedKvasirDataset:
        """Thin wrapper that injects bias markers before the transform."""

        def __init__(self, base_dataset, markers, msize):
            self.base = base_dataset
            self.markers = markers
            self.msize = msize

        def __len__(self):
            return len(self.base)

        def __getitem__(self, idx):
            img_path = self.base.image_paths[idx]
            label = self.base.labels[idx]
            img_id = self.base.image_ids[idx]
            class_name = self.base.idx_to_class[label]

            image = Image.open(img_path).convert('RGB')

            # Inject shortcut marker for affected classes
            color = self.markers.get(class_name, None)
            if color is not None:
                image = add_shortcut_marker_pil(
                    image, color, marker_size=self.msize)

            image = self.base.transform(image)
            return image, label, img_id

    return BiasedKvasirDataset(dataset, bias_markers, marker_size)
