import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from model import DehazeAutoEncoder100M
from dataset import SmokeBenchDataset
from loss import DehazeLoss


# ---------------- PSNR ----------------
def psnr(pred, gt):
    mse = torch.mean((pred - gt) ** 2)
    return 10 * torch.log10(1.0 / mse)


# ---------------- EPOCH LOOP ----------------
def run_epoch(model, loader, loss_fn, optimizer=None, device="cuda"):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_psnr = 0.0

    for hazy, gt in tqdm(loader, leave=False):
        hazy = hazy.to(device)
        gt = gt.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            pred = model(hazy)
            loss = loss_fn(pred, gt)
            if is_train:
                loss.backward()
                optimizer.step()

        total_loss += loss.item()
        if not is_train:
            total_psnr += psnr(pred, gt).item()

    if is_train:
        return total_loss / len(loader)
    else:
        return total_loss / len(loader), total_psnr / len(loader)


# ---------------- MAIN ----------------
def main():
    device = "cuda"
    start_epoch = 13          # CONTINUE FROM HERE
    total_epochs = 100

    # -------- LOAD MODEL --------
    model = DehazeAutoEncoder100M().to(device)
    model.load_state_dict(torch.load("best_100M.pth", map_location=device))

    # -------- LOSS & OPT --------
    loss_fn = DehazeLoss(device)
    optimizer = optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )

    # -------- DATA --------
    train_ds = SmokeBenchDataset("D:/autencoder/SmokeBench", split="train")
    val_ds   = SmokeBenchDataset("D:/autencoder/SmokeBench", split="test")

    train_dl = DataLoader(
        train_ds, batch_size=16, shuffle=True,
        num_workers=6, pin_memory=True
    )
    val_dl = DataLoader(
        val_ds, batch_size=16, shuffle=False,
        num_workers=6, pin_memory=True
    )

    # -------- W&B RESUME SAME RUN --------
    wandb.init(
        project="smokebench-dehazing",
        id="o13gedls",      # YOUR RUN ID
        resume="must"
    )

    best_val = float("inf")

    # -------- TRAIN --------
    for epoch in range(start_epoch, total_epochs + 1):
        print(f"\nEpoch {epoch}/{total_epochs}")

        train_loss = run_epoch(
            model, train_dl, loss_fn, optimizer, device
        )

        val_loss, val_psnr = run_epoch(
            model, val_dl, loss_fn, None, device
        )

        wandb.log({
            "epoch": epoch,
            "train/loss": train_loss,
            "val/loss": val_loss,
            "val/psnr": val_psnr
        })

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"PSNR: {val_psnr:.2f} dB"
        )

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "best_100M.pth")

        torch.save(model.state_dict(), f"epoch_{epoch}.pth")

    wandb.finish()


if __name__ == "__main__":
    main()
