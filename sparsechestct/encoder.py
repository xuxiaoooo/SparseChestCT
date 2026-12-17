"""Optional adapter for a frozen torchvision ResNet-50."""

import numpy as np
import torch
from torch import nn


def frozen_encoder(resnet: nn.Module, *, device="cpu"):
    """Freeze a supplied ResNet-50 and return a grayscale crop encoder.

    Supply an initialized torchvision model with its original pooling layer.
    This function leaves out the final classification layer. The returned
    encoder shares the frozen feature layers with the supplied model.
    """
    trunk = nn.Sequential(*list(resnet.children())[:-1]).to(device)
    trunk.requires_grad_(False).eval()
    center = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    scale = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def encode(crops: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.ascontiguousarray(crops), device=device, dtype=torch.float32)
        if x.ndim != 3 or not len(x):
            raise ValueError("expected grayscale crops with shape (N,H,W)")
        # Broadcasting duplicates the grayscale channel before ImageNet scaling.
        features = trunk.eval()((x[:, None] - center) / scale).flatten(1)
        # Match the precision of the stored crop embeddings.
        return features.half().float().cpu().numpy()

    return encode
