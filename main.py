#!/usr/bin/env python
# coding: utf-8

# In[1]:
import torch
import torchvision
from torchvision import transforms
import os

import dataloader 

from torch.utils.data import DataLoader
import simclr


def main():
    NUM_WORKERS = os.cpu_count()

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    print("Device:", device)
    print("Number of workers:", NUM_WORKERS)


    pretrain, train_eval, test_eval, info = dataloader.get_datasets("bloodmnist", size = 64)


    loader = DataLoader(pretrain, batch_size=256, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)

    model = simclr.SimCLR()
    trainer = simclr.SimCLRTrainer(model, loader, device=device, ckpt_name="128_last.pt")
    trainer.fit(100)



if __name__ == "__main__":
    main()
