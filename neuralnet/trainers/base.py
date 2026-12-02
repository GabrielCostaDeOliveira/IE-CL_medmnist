import torch
import os

class Trainer:
    def __init__(self, model,loader, optimizer, ckpt_dir, ckpt_name, device = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.ckpt_dir = ckpt_dir
        self.ckpt_name = ckpt_name
        self.losses = []
        self.start_epoch = 0
        self.loader = loader
        os.makedirs(ckpt_dir, exist_ok=True)

    @property
    def ckpt_path(self):
        return os.path.join(self.ckpt_dir, self.ckpt_name)

    def compute_loss(self, batch):
        raise NotImplementedError

    def train_one_epoch(self):
        self.set_train_mode()  
        total, n = 0.0, 0
        for batch in self.loader:
            loss = self.compute_loss(batch)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            total += loss.item()
            n += 1
        return total / max(n, 1)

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

    def set_train_mode(self):
        self.model.train()

    def checkpoint_state(self):
        return {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "losses": self.losses,
        }

    def restore_state(self, ckpt):
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.losses = ckpt["losses"]


    def save(self, epoch):
        torch.save({"epoch": epoch, **self.checkpoint_state()}, self.ckpt_path)


    def load(self, path=None):
        path = path or self.ckpt_path
        if not os.path.exists(path):
            print("no checkpoint found, starting from scratch")
            return False
        ckpt = torch.load(path, map_location=self.device)
        self.restore_state(ckpt)
        self.start_epoch = ckpt["epoch"] + 1
        print(f"resumed from epoch {self.start_epoch}")
        return True
