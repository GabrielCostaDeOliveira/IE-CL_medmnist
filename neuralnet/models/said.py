import torch
import torch.nn as nn
from torch.func import rearrange

class SAIB(nn.Module):
    def __init__(self, batch_size, p=4):
        super().__init__()
        self.p = p
        B = batch_size
        self.conv1 = nn.Conv2d(B, 2 * B, kernel_size=1)                  # 1×1, expands B -> 2B
        self.conv3 = nn.Conv2d(2 * B, 2 * B, kernel_size=3, padding=1)   # 3×3
        self.conv1b = nn.Conv2d(2 * B, B, kernel_size=1)                 # 1×1, back to B
        self.act = nn.SiLU()

    def forward(self, x):                                    # x: [B, 3, H, W]
        B, C, H, W = x.shape

        # Phase 1: patchify, mini-batch in the channel dimension
        P = rearrange(x, "b c (h p1) (w p2) -> 1 b (c h w) (p1 p2)", p1=self.p, p2=self.p)

        # Phase 2: 1×1 -> 3×3 -> 1×1, expansion ratio 2, two skip connections
        h = self.act(self.conv1(P))
        h = h + self.act(self.conv3(h))                      # skip connection 1
        P_out = P + self.conv1b(h)                           # skip connection 2

        # Phase 3: reshape back to the image layout + third skip connection
        return x + rearrange(P_out, "1 b (c h w) (p1 p2) -> b c (h p1) (w p2)",
                             c=C, h=H // self.p, p1=self.p, p2=self.p)

class SAIBv3(nn.Module):
    def __init__(self, batch_size, img_size=64, in_chans=3, p=4):
        super().__init__()

        assert img_size % p == 0, "img_size precisa ser divisível por p"

        self.p = p
        B = batch_size

        # Sec. 3.3: 1×1 (B→2B) -> 3×3 (2B→2B) -> 1×1 (2B→B), cada conv seguida de BN
        self.conv1 = nn.Conv2d(B, 2 * B, kernel_size=1, bias=False)                 # 1×1, expands B -> 2B
        self.bn1 = nn.BatchNorm2d(2 * B)
        self.conv3 = nn.Conv2d(2 * B, 2 * B, kernel_size=3, padding=1, bias=False)  # 3×3
        self.bn3 = nn.BatchNorm2d(2 * B)
        self.conv1b = nn.Conv2d(2 * B, B, kernel_size=1, bias=False)                # 1×1, back to B
        self.bn1b = nn.BatchNorm2d(B)

        self.act = nn.SiLU()   # Swish

    def forward(self, x):                                    # x: [B, 3, H, W]
        B, C, H, W = x.shape

        # Phase 1: patchify, mini-batch in the channel dimension
        P = rearrange(x, "b c (h p1) (w p2) -> 1 b (c h w) (p1 p2)", p1=self.p, p2=self.p)

        # Phase 2: conv stack com BN + Swish, expansion ratio 2, two skip connections
        h = self.act(self.bn1(self.conv1(P)))
        h = h + self.act(self.bn3(self.conv3(h)))            # skip connection 1
        P_out = P + self.bn1b(self.conv1b(h))                # skip connection 2

        # Phase 3: reshape back to the image layout + third skip connection
        return x + rearrange(P_out, "1 b (c h w) (p1 p2) -> b c (h p1) (w p2)",
                             c=C, h=H // self.p, p1=self.p, p2=self.p)
