import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from model import DehazeAutoEncoder100M
from dataset import SmokeBenchDataset
from loss import DehazeLoss


def psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2)
    return 10 * torch.log10(1.0 / mse)


def run_epoch(model, loader, loss_fn, opt=None, device="cuda", log_images=False):
    train = opt is not None
    model.train() if train else model.eval()

    total_loss = 0
    total_psnr = 0

    pbar = tqdm(loader, leave=False)

    for i, (hazy, gt) in enumerate(pbar):
        hazy, gt = hazy.to(device), gt.to(device)

        if train:
            opt.zero_grad()

        with torch.set_grad_enabled(train):
            pred = model(hazy)
            loss = loss_fn(pred, gt)

            if train:
                loss.backward()
                opt.step()

        total_loss += loss.item()

        if not train:
            total_psnr += psnr(pred, gt).item()

        # ---- W&B batch logging (TRAIN ONLY) ----
        if train:
            wandb.log({"train/loss": loss.item()})

        # ---- Log images ONCE per epoch ----
        if log_images and i == 0:
            imgs = []
            for b in range(min(4, hazy.size(0))):
                imgs.append(
                    wandb.Image(
                        torch.cat([hazy[b], pred[b], gt[b]], dim=2),
                        caption="Hazy | Pred | GT"
                    )
                )
            wandb.log({"val/examples": imgs})

        pbar.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(loader)

    if train:
        return avg_loss
    else:
        avg_psnr = total_psnr / len(loader)
        return avg_loss, avg_psnr


def main():
    device = "cuda"
    torch.backends.cudnn.benchmark = True

    # ---------------- W&B INIT ----------------
    wandb.init(
        project="smokebench-dehazing",
        name="AE-100M-bs16",
        config={
            "model": "DehazeAutoEncoder100M",
            "batch_size": 16,
            "img_size": 256,
            "lr": 1e-4,
            "loss": "L1 + VGG",
            "params": "~100M"
        }
    )

    model = DehazeAutoEncoder100M().to(device)
    loss_fn = DehazeLoss(device)
    opt = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    train_ds = SmokeBenchDataset(r"D:\autencoder\SmokeBench", "train")
    val_ds   = SmokeBenchDataset(r"D:\autencoder\SmokeBench", "test")

    train_dl = DataLoader(train_ds, batch_size=16, shuffle=True,
                          num_workers=6, pin_memory=True)
    val_dl = DataLoader(val_ds, batch_size=16, shuffle=False,
                        num_workers=6, pin_memory=True)

    best = 1e9

    for epoch in range(1, 101):
        print(f"\nEpoch {epoch}/100")

        train_loss = run_epoch(
            model, train_dl, loss_fn, opt, device
        )

        val_loss, val_psnr = run_epoch(
            model, val_dl, loss_fn, None, device, log_images=True
        )

        # ---- W&B epoch logging ----
        wandb.log({
            "epoch": epoch,
            "val/loss": val_loss,
            "val/psnr": val_psnr
        })

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"PSNR: {val_psnr:.2f} dB"
        )

        if val_loss < best:
            best = val_loss
            torch.save(model.state_dict(), "best_100M.pth")
            print("✔ saved best model")

    wandb.finish()


if __name__ == "__main__":
    main()
