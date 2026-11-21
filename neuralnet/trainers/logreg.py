from .base import Trainer

import torch

import torch.nn.functional as F

class LogRegTrainer(Trainer):
    def __init__(self, model, loader, lr=3e-4,
                 device=None, ckpt_dir="checkpoints", ckpt_name="last.pt"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        super().__init__(model, optimizer, ckpt_dir, ckpt_name, device)

        self.loader = loader


    def train_one_epoch(self):
        total = 0.0
        self.model.train()
        for x, y in self.loader:
            x, y = x.to(self.device), y.to(self.device)
            loss = F.cross_entropy(self.model(x), y)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / len(self.loader)
