from  .base import Trainer

import torch

import torch.nn.functional as F

class SimCLRTrainer(Trainer):
    def __init__(self, model, loader, lr=3e-4, temperature=0.07,
                 device=None, ckpt_dir="checkpoints", ckpt_name="last.pt"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        super().__init__(model, loader, optimizer, ckpt_dir, ckpt_name, device)

        self.temperature = temperature

    def _infoNCE(self, z1, z2, temperature):
        N = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2]), dim=1)
        sim = z @ z.T / temperature
        sim.fill_diagonal_(float("-inf"))
        targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
        return F.cross_entropy(sim, targets)

    def compute_loss(self, batch):
        (x1, x2), _ = batch
        x1, x2 = x1.to(self.device), x2.to(self.device)
        _, z1 = self.model(x1)
        _, z2 = self.model(x2)
        return self._infoNCE(z1, z2, self.temperature)

