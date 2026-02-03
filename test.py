import os
import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from model import DehazeAutoEncoder100M
from dataset import SmokeBenchDataset


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------- paths --------
    data_root = r"D:\autencoder\SmokeBench"
    split = "test"
    ckpt_path = "best_100M.pth"   # change if needed

    out_root = "results"
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(f"{out_root}/hazy", exist_ok=True)
    os.makedirs(f"{out_root}/pred", exist_ok=True)
    os.makedirs(f"{out_root}/gt", exist_ok=True)
    os.makedirs(f"{out_root}/concat", exist_ok=True)

    # -------- model --------
    model = DehazeAutoEncoder100M().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # -------- data --------
    dataset = SmokeBenchDataset(data_root, split=split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    print(f"Saving results to: {out_root}/")

    with torch.no_grad():
        for idx, (hazy, gt) in enumerate(tqdm(loader)):
            hazy = hazy.to(device)
            gt = gt.to(device)

            pred = model(hazy)

            # filenames
            name = f"{idx:04d}.png"

            # save individual
            save_image(hazy, f"{out_root}/hazy/{name}")
            save_image(pred, f"{out_root}/pred/{name}")
            save_image(gt,   f"{out_root}/gt/{name}")

            # save concatenated: [hazy | pred | gt]
            concat = torch.cat([hazy, pred, gt], dim=3)
            save_image(concat, f"{out_root}/concat/{name}")

    print("Done. Images saved.")


if __name__ == "__main__":
    main()
