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


class SAIBv2(nn.Module):
    """SAIB - Sample Augmentation Incremental Block.

    Referências (Zhang et al., "Maximizing Incremental Information Entropy for
    Contrastive Learning", ICLR 2026):
      - p.6, Sec. 3.3, parágrafo "Sample Augmentation Incremental Block (SAIB)"
      - p.16-17, Apêndice C.1, Eq. 22-23
      - p.17, Figura 6 e legenda
    """
    def __init__(self, batch_size, in_channels, img_size, p):
        super().__init__()
        # p.6: "the mini-batch occupies the channel dimension" -> o número de
        # canais das convs = batch size. Logo o batch é FIXO (use drop_last=True).
        # p.17 (legenda Fig. 6): "the batch occupies the position of the original channel"
        B = batch_size
        self.batch_size = B
        self.p = p
        n_patches = in_channels * (img_size // p) * (img_size // p)

        # p.6: "couples ViT-style positional encoding (Dosovitskiy et al.)"
        # p.17 (legenda Fig. 6): "reconstructed back to the original position
        # through positional coding" -> embedding posicional aprendível estilo ViT,
        # um vetor por patch, compartilhado entre amostras.
        # (inicialização trunc_normal(0.02) = padrão do ViT; o artigo não especifica)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, n_patches, p * p))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # p.17 (legenda Fig. 6): "All the convolutions in this block are cascaded
        # with BN layers and Swish" -> Conv -> BN -> Swish(SiLU) em todas.
        def cbs(cin, cout, k):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel_size=k, padding=k // 2),
                nn.BatchNorm2d(cout),
                nn.SiLU(),
            )

        # p.17, Apêndice C.1 (lista abaixo da Eq. 22), A = W4 M3 W3 M2 W2 M1 W1:
        #   W1 ∈ R^{D×D}   : 1×1 conv
        #   W2 ∈ R^{2D×D}  : 3×3 conv "that doubles the channel dimension"
        #   W3 ∈ R^{2D×2D} : 1×1 conv
        #   W4 ∈ R^{D×2D}  : 1×1 conv
        # p.6: "channel expansion ratio 2"
        self.W1 = cbs(B, B, 1)
        self.W2 = cbs(B, 2 * B, 3)
        self.W3 = cbs(2 * B, 2 * B, 1)
        self.W4 = cbs(2 * B, B, 1)

        # p.17, Apêndice C.1, Eq. 23: "i.i.d. Gaussian initialisation of
        # variance 2/fan_in" -> Kaiming normal (fan_in)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):                                   # x: [B, C, H, W]
        B, C, H, W = x.shape
        assert B == self.batch_size, "SAIB tem batch fixo: use drop_last=True"
        p = self.p

        # p.6: "The input X ∈ R^{3×H×W} is first patchified into a matrix
        # P ∈ R^{(C·H/p·W/p)×(p²)} ... where the mini-batch occupies the channel dimension"
        P = rearrange(x, "b c (h p1) (w p2) -> 1 b (c h w) (p1 p2)", p1=p, p2=p)
        P = P + self.pos_embed                              # p.6 / p.17: positional encoding

        # p.6: "1×1-Conv → 3×3-Conv → 1×1-Conv layers ... wrapped by two skip connections"
        z = self.W1(P)
        z = self.W2(z)
        z = z + self.W3(z)          # skip connection 1 (posição exata não descrita no texto;
                                    #  é o único ponto interno onde as dimensões batem: 2D->2D)
        z = self.W4(z)
        P_out = P + z               # skip connection 2 - p.16, Eq. 22: f(x) = x + A x

        # p.6: "we reshape P' back to the spatial layout and add a troisième
        # skip connection X' = X + reshape(P')"
        # ATENÇÃO: literal do artigo. Como P' já contém P (= X), isso dá 2X + reshape(A·P).
        return x + rearrange(P_out, "1 b (c h w) (p1 p2) -> b c (h p1) (w p2)",
                             c=C, h=H // p, p1=p, p2=p)
