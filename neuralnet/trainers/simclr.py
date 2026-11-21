from  .base import Trainer

import torch

import torch.nn.functional as F

class SimCLRTrainer(Trainer):
    def __init__(self, model, loader, lr=3e-4, temperature=0.07,
                 device=None, ckpt_dir="checkpoints", ckpt_name="last.pt"):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        super().__init__(model, optimizer, ckpt_dir, ckpt_name, device)

        self.loader = loader
        self.temperature = temperature

    def _nt_xent(self, z1, z2, temperature):
        N = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2]), dim=1)
        sim = z @ z.T / temperature
        sim.fill_diagonal_(float("-inf"))
        targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
        return F.cross_entropy(sim, targets)

    def train_one_epoch(self):
        self.model.train()
        total = 0.0
        for (x1, x2), _ in self.loader:
            x1, x2 = x1.to(self.device), x2.to(self.device)
            _, z1 = self.model(x1)
            _, z2 = self.model(x2)
            loss = self._nt_xent(z1, z2, self.temperature)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / len(self.loader)
