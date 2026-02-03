import torch
from dataset import SmokeBenchDataset

ds = SmokeBenchDataset("SmokeBench", "val")
hazy, gt = ds[0]

print("Hazy–GT MSE:", torch.mean((hazy - gt) ** 2).item())
