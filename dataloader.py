from torch import transpose
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import medmnist
from medmnist import INFO, Evaluator

import torchvision.transforms as transforms
import medmnist
from medmnist import INFO


class ContrastiveTransformations:
    def __init__(self, base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views = n_views

    def __call__(self, x):
        return [self.base_transforms(x) for _ in range(self.n_views)]



def get_datasets(data_flag: str, size: int = 28):

    info = INFO[data_flag]
    if info["n_channels"] != 3:
        raise ValueError(f"{data_flag} has {info['n_channels']} channels; only 3-channel datasets are supported")

    DataClass = getattr(medmnist, info["python_class"])


    contrast = transforms.Compose([transforms.RandomHorizontalFlip(),
        transforms.RandomResizedCrop(size=size),
        transforms.RandomApply([ transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.1) ], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=9),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    kw = dict(size=size, download=True,)

    pretrain = DataClass(split="train", transform=ContrastiveTransformations(contrast), **kw)
    train_eval = DataClass(split="train", **kw, transform = transforms.ToTensor())
    test_eval = DataClass(split="test", **kw, transform = transforms.ToTensor())
    return pretrain, train_eval, test_eval, info


