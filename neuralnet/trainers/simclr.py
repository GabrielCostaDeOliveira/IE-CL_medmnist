from  .base import Trainer

import torch

import torch.nn.functional as F

import math


class SimCLRTrainer(Trainer):
    def __init__(self, model, loader, saib, lr=3e-4, temperature=0.07, saib_wd=1e-4,   
                 lam=0.2, beta=0.09, device=None, ckpt_dir="checkpoints", ckpt_name="last.pt"):

        optimizer = torch.optim.Adam([
            {"params": model.parameters(), "weight_decay": 0.0},
            {"params": saib.parameters(),  "weight_decay": saib_wd},
        ], lr=lr)

        super().__init__(model, loader, optimizer, ckpt_dir, ckpt_name, device)

        self.saib = saib.to(device)
        
        self.temperature = temperature
        self.lam = lam
        self.beta = beta

    @staticmethod
    def _entropy(z, eps=1e-6):
        # H = 1/2 Σ_k log(2πe σ_k²): Gaussiana diagonal (hipótese da Eq. 16, p.6)
        var = z.var(dim=0) + eps
        return 0.5 * torch.log(2 * math.pi * math.e * var).sum()

    def _kl(self, z_saib, z_anchor, eps=1e-6):
        d = z_anchor.shape[1]
        mu_phi = z_saib.mean(0)
        mu = z_anchor.mean(0)
        sigma0_sq = z_anchor.var(0).mean() + eps
        return (self._entropy(z_saib)
                + ((mu_phi - mu) ** 2).sum() / (2 * sigma0_sq)
                + d / 2 * torch.log(2 * math.pi * sigma0_sq))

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
        x2 = self.saib(x2)
        _, z1 = self.model(x1)
        _, z2 = self.model(x2)
        return self._infoNCE(z1, z2, self.temperature) + self.beta * self._kl(z2.detach(), z1)   - self.lam * self._entropy(z2)  

    def checkpoint_state(self):
        state = super().checkpoint_state()
        state["said"] = self.saib.state_dict()
        return state

    def restore_state(self, ckpt):
        super().restore_state(ckpt)
        self.saib.load_state_dict(ckpt["said"])

    def set_train_mode(self):
        super().set_train_mode()
        self.saib.train()
