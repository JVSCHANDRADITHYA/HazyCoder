import torch
import torch.nn as nn
from torchvision.models import vgg16


class VGGPerceptualLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = vgg16(weights="DEFAULT").features[:16].to(device)
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg.eval()
        self.l1 = nn.L1Loss()

    def forward(self, x, y):
        return self.l1(self.vgg(x), self.vgg(y))


class DehazeLoss(nn.Module):
    def __init__(self, device, alpha=1.0, beta=0.05):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.perc = VGGPerceptualLoss(device)
        self.alpha = alpha
        self.beta = beta

    def forward(self, pred, gt):
        return self.alpha * self.l1(pred, gt) + self.beta * self.perc(pred, gt)
