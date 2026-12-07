import os
import torch

from torch import nn
import torchvision

from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm  

def apply_spectral_norm(module):                                     # NOVO
    """Aplica SN em todas as nn.Conv2d dentro do módulo (p.7)."""
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d):
            setattr(module, name, spectral_norm(child))
        else:
            apply_spectral_norm(child)

class SimCLR(nn.Module):
    def __init__(self, proj_dim=128, in_channels=3):
        super().__init__()
        self.encoder = torchvision.models.resnet18(weights=None)
        self.encoder.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder.maxpool = nn.Identity()

        feat_dim = self.encoder.fc.in_features  
        self.encoder.fc = nn.Identity()

        apply_spectral_norm(self.encoder)

        self.projector = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim),
        )

    def forward(self, x):
        f = self.encoder(x)      # [N, 512]
        g = self.projector(f)    # [N, proj_dim]
        return f, g
