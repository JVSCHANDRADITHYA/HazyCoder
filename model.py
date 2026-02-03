import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------
# Blocks
# ------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1, d=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, s, p, dilation=d, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResBlock(nn.Module):
    def __init__(self, ch, d=1):
        super().__init__()
        self.block = nn.Sequential(
            ConvBlock(ch, ch, d=d, p=d),
            nn.Conv2d(ch, ch, 3, padding=d, dilation=d, bias=False),
            nn.BatchNorm2d(ch)
        )

    def forward(self, x):
        return F.relu(x + self.block(x), inplace=True)


# ------------------
# Encoder
# ------------------

class Encoder(nn.Module):
    def __init__(self, base=96):
        super().__init__()

        self.e1 = nn.Sequential(
            ConvBlock(3, base),
            ConvBlock(base, base)
        )

        self.e2 = nn.Sequential(
            ConvBlock(base, base * 2, s=2),
            ConvBlock(base * 2, base * 2)
        )

        self.e3 = nn.Sequential(
            ConvBlock(base * 2, base * 4, s=2),
            ConvBlock(base * 4, base * 4)
        )

        self.e4 = nn.Sequential(
            ConvBlock(base * 4, base * 8, s=2),
            ConvBlock(base * 8, base * 8)
        )

        self.e5 = nn.Sequential(
            ConvBlock(base * 8, base * 16, s=2),
            ConvBlock(base * 16, base * 16)
        )

    def forward(self, x):
        e1 = self.e1(x)   # 96
        e2 = self.e2(e1)  # 192
        e3 = self.e3(e2)  # 384
        e4 = self.e4(e3)  # 768
        e5 = self.e5(e4)  # 1536
        return e1, e2, e3, e4, e5


# ------------------
# Bottleneck (~HEAVY)
# ------------------

class Bottleneck(nn.Module):
    def __init__(self, ch=1536):
        super().__init__()
        self.blocks = nn.Sequential(
            ResBlock(ch, d=1),
            ResBlock(ch, d=2),
            ResBlock(ch, d=4),
            ResBlock(ch, d=8),
            ResBlock(ch, d=16),
            ResBlock(ch, d=1),
            ResBlock(ch, d=2),
            ResBlock(ch, d=4)
        )

    def forward(self, x):
        return self.blocks(x)


# ------------------
# Decoder
# ------------------

class Decoder(nn.Module):
    def __init__(self, base=96):
        super().__init__()

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 4, 2, 1)
        self.d4 = ConvBlock(base * 16, base * 8)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1)
        self.d3 = ConvBlock(base * 8, base * 4)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1)
        self.d2 = ConvBlock(base * 4, base * 2)

        self.up1 = nn.ConvTranspose2d(base * 2, base, 4, 2, 1)
        self.d1 = ConvBlock(base * 2, base)

        self.final = nn.Conv2d(base, 3, 3, padding=1)

    def forward(self, e1, e2, e3, e4, x):
        x = self.d4(torch.cat([self.up4(x), e4], dim=1))
        x = self.d3(torch.cat([self.up3(x), e3], dim=1))
        x = self.d2(torch.cat([self.up2(x), e2], dim=1))
        x = self.d1(torch.cat([self.up1(x), e1], dim=1))
        return torch.sigmoid(self.final(x))


# ------------------
# Full Model
# ------------------

class DehazeAutoEncoder100M(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.bot = Bottleneck()
        self.dec = Decoder()

    def forward(self, x):
        e1, e2, e3, e4, e5 = self.enc(x)
        b = self.bot(e5)
        return self.dec(e1, e2, e3, e4, b)
