#!/usr/bin/env python
import torch
from torch.utils.data import DataLoader, TensorDataset, default_collate
import torchvision
from torchvision import transforms
import os

import data

from neuralnet.models import simclr
from neuralnet.models.logreg import LogisticRegression
from neuralnet.trainers.logreg import LogRegTrainer
from neuralnet.trainers.simclr import SimCLRTrainer

from neuralnet.models.said import SAIBv3

from medmnist import INFO

from sklearn.metrics import classification_report


NUM_WORKERS = os.cpu_count()
DIM_SIZE = 64
PROJ_DIM = 128
DATASET_NAME = "retinamnist"
SUFFIX_NAME = "_refat_saidv3"
EVAL_TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

def make_feature(simclr_model, dataclass, batch_size=256):
    loader = DataLoader(dataclass, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

    simclr_model.eval()
    with torch.no_grad():
        feats, labels = zip(*[(simclr_model(x.to(device))[0].cpu(), y) for x, y in loader])
    feats = torch.cat(feats)                       # [N, 512]
    labels = torch.cat(labels).squeeze(1).long()   # [N]
    return TensorDataset(feats, labels)


def main():

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print("Device:", device)
    print("Number of workers:", NUM_WORKERS)

    DataClass = data.getdataclass(DATASET_NAME, size = DIM_SIZE)

    dataclass = DataClass(split="train", transform=data.ContrastiveTransformations(DIM_SIZE), size=DIM_SIZE, download=True)

    dataloader = DataLoader(dataclass, batch_size=256, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)

    model = simclr.SimCLR(proj_dim=PROJ_DIM)

    said = SAIBv3(
        batch_size = 256,
        img_size = DIM_SIZE,
        p = 8
        )

    trainer = SimCLRTrainer (
            model = model,
            saib= said,
            loader=dataloader,
            device=device,
            ckpt_name=f"last_simclr_{DATASET_NAME+SUFFIX_NAME}.pt"
    )

    trainer.fit(100)

    ###### train log reg

    train_ds = DataClass(split="train", transform=EVAL_TRANSFORM, size=DIM_SIZE, download=True)

    feat_loader  = DataLoader(make_feature(model, train_ds), batch_size=256, shuffle=True, drop_last=True, num_workers=NUM_WORKERS)

    info = INFO[DATASET_NAME]
    logreg_model = LogisticRegression(dim_in=512, dim_out=len(info["label"]))
    logreg_trainer = LogRegTrainer(model=logreg_model, loader=feat_loader, ckpt_name=f"last_logreg_{DATASET_NAME + SUFFIX_NAME}.pt")
    logreg_trainer.fit(100)

    ######### test evaluation 

    test_ds = DataClass(split="test", transform=EVAL_TRANSFORM, size=DIM_SIZE, download=True)
    test_feats, test_labels = make_feature(model, test_ds).tensors    # [N, 512], [N]

    logreg_model.eval()
    with torch.no_grad():
        y_pred = logreg_model(test_feats.to(device)).argmax(dim=1).cpu()   # [N] predicted classes

    class_names = [info["label"][str(i)] for i in range(len(info["label"]))]
    report = classification_report(test_labels, y_pred, target_names=class_names, digits=4)
    print(report)
    with open(f"report_{DATASET_NAME+SUFFIX_NAME}.txt", "w") as f:
        f.write(report)  

if __name__ == "__main__":
    main()
