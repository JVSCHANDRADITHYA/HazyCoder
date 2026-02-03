import os
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


class SmokeBenchDataset(Dataset):
    def __init__(self, root, split="train", size=256):
        self.gt_dir = os.path.join(root, split, "GT")
        self.hazy_dir = os.path.join(root, split, "Hazy")

        assert os.path.isdir(self.gt_dir), f"Missing {self.gt_dir}"
        assert os.path.isdir(self.hazy_dir), f"Missing {self.hazy_dir}"

        gt_files = set(os.listdir(self.gt_dir))
        hazy_files = set(os.listdir(self.hazy_dir))

        # keep only valid pairs
        self.files = sorted(list(gt_files & hazy_files))

        print(
            f"[{split}] Using {len(self.files)} valid image pairs "
            f"(GT ∩ Hazy)"
        )

        self.tf = T.Compose([
            T.Resize(size + 64),
            T.CenterCrop(size),
            T.ToTensor()
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        gt_path = os.path.join(self.gt_dir, fname)
        hazy_path = os.path.join(self.hazy_dir, fname)

        gt = Image.open(gt_path).convert("RGB")
        hazy = Image.open(hazy_path).convert("RGB")

        return self.tf(hazy), self.tf(gt)
