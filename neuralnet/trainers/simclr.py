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
        # H = 1/2 Σ_k log(2πe σ_k²): Gaussiana diagonal (hipótese da Eq. 16, p.6).
        # Média por dimensão (não soma) para ficar na mesma escala do InfoNCE.
        # z deve estar normalizado (F.normalize), senão a entropia é ilimitada:
        # basta aumentar a escala de z para H -> +inf (colapso observado nas runs "_full").
        var = z.var(dim=0) + eps
        return 0.5 * torch.log(2 * math.pi * math.e * var).mean()

    def _kl(self, z_saib, z_anchor, eps=1e-6):
        # KL(p_phi || q), q = N(mu, sigma0² I) (Eq. 15-16, p.6), por dimensão:
        #   -H(p_phi) + (||mu_phi - mu||² + tr(Σ_phi)) / (2 σ0² d) + 1/2 log(2π σ0²)
        # Estatísticas da âncora são alvo fixo (detach): o KL regulariza o lado SAIB,
        # e não empurra a variância da âncora para zero.
        d = z_anchor.shape[1]
        z_anchor = z_anchor.detach()
        mu_phi = z_saib.mean(0)
        mu = z_anchor.mean(0)
        sigma0_sq = z_anchor.var(0).mean() + eps
        return (-self._entropy(z_saib)
                + (((mu_phi - mu) ** 2).sum() + z_saib.var(0).sum()) / (2 * sigma0_sq * d)
                + 0.5 * torch.log(2 * math.pi * sigma0_sq))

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
        nce = self._infoNCE(z1, z2, self.temperature)
        n1, n2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
        kl = self._kl(n2, n1)
        ent = self._entropy(n2)
        self.last_terms = {"nce": nce.item(), "kl": kl.item(), "ent": ent.item()}
        return nce + self.beta * kl - self.lam * ent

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
