import os
import torch

from torch import nn
import torchvision

from torch.nn import functional as F


class SimCLR(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()
        self.encoder = torchvision.models.resnet18(weights=None)
        # adapt to 28x28 images (see earlier): small first conv, no maxpool
        self.encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.encoder.maxpool = nn.Identity()
        self.encoder.fc = nn.Identity()          # remove the 1000-class layer → outputs 512 features
        self.projector = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, proj_dim),
        )

    def forward(self, x):
        h = self.encoder(x)      # [N, 512] representation (what you keep)
        z = self.projector(h)    # [N, 128] used only for the loss
        return h, z


class SimCLRTrainer:
    def __init__(self, model, loader, lr=3e-4, temperature=0.07, device=None, ckpt_dir="checkpoints", ckpt_name = "/last.pt"):
        self.device = device
        self.model = model.to(self.device)
        self.loader = loader
        self.ckpt_name = ckpt_name
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.temperature = temperature
        self.ckpt_dir = ckpt_dir
        self.losses = []
        self.start_epoch = 0
        os.makedirs(ckpt_dir, exist_ok=True)

    def __nt_xent(self, z1, z2, temperature=1):
        N = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2]), dim=1)          # [2N, d], unit length
        sim = z @ z.T / temperature                           # cosine similarities [2N, 2N]
        sim.fill_diagonal_(float('-inf'))                     # ignore self-similarity
        # positive for row i is its other view: i+N for the first half, i-N for the second
        targets = torch.cat([torch.arange(N, 2 * N), torch.arange(0, N)]).to(z.device)
        return F.cross_entropy(sim, targets)

    def train_one_epoch(self):
        self.model.train()
        total = 0
        for (x1, x2), _ in self.loader:
            x1, x2 = x1.to(self.device), x2.to(self.device)
            _, z1 = self.model(x1)
            _, z2 = self.model(x2)
            loss = self.__nt_xent(z1, z2, self.temperature)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / len(self.loader)

    def fit(self, epochs, resume=True):
        if resume:
            self.load()

        if self.start_epoch >= epochs:
            print(f"already trained for {self.start_epoch} epochs, skipping training")
            return

        for epoch in range(self.start_epoch, epochs):
            loss = self.train_one_epoch()
            self.losses.append(loss)
            print(f"epoch {epoch}: loss {loss:.4f}")
            self.save(epoch)

    def save(self, epoch):
        torch.save({
            "epoch": epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "losses": self.losses,
        }, f"{self.ckpt_dir}/{self.ckpt_name}")

    def load(self, path=None):
        path = path or f"{self.ckpt_dir}/{self.ckpt_name}"
        if not os.path.exists(path):
            print("no checkpoint found, starting from scratch")
            return False
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.losses = ckpt["losses"]
        self.start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {self.start_epoch}")
        return True
