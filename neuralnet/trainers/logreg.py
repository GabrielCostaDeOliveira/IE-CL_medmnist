from .base import Trainer

import torch

import torch.nn.functional as F

class LogRegTrainer(Trainer):
    def __init__(self, model, loader, lr=3e-4,
                 device=None, ckpt_dir="checkpoints", ckpt_name="last.pt"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        super().__init__(model, loader, optimizer, ckpt_dir, ckpt_name, device)

    def compute_loss(self, batch):
        self.model.train()
        x, y = batch
        return F.cross_entropy(self.model(x), y)
