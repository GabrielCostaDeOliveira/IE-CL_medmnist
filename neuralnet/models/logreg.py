import torch
import torch.nn as nn


class LogisticRegression(nn.Module):
    def __init__(self, dim_in, dim_out) :
        super().__init__()
        self.model = nn.Linear(dim_in, dim_out)
        

    def forward(self, x):
        return self.model(x)



