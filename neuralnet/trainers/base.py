import torch
import os

class Trainer:
    def __init__(self, model, optimizer, ckpt_dir, ckpt_name, device) -> None:
        self.device = device
        self.model = model.to(device)
        self.optimizer = optimizer
        self.ckpt_dir = ckpt_dir
        self.ckpt_name = ckpt_name
        self.losses = []
        self.start_epoch = 0
        os.makedirs(ckpt_dir, exist_ok=True)

    @property
    def ckpt_path(self):
        return os.path.join(self.ckpt_dir, self.ckpt_name)

    def train_one_epoch(self):
        raise NotImplementedError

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
        }, self.ckpt_path)

    def load(self, path=None):
        path = path or self.ckpt_path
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
