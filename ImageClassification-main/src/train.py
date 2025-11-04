import argparse, os, time
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from .config import Config
from .utils import set_seed, accuracy, LabelSmoothingCE
from .data import get_loaders
from .models.cifar_cnn import CIFAR100CNN

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="./data")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-dir", type=str, default="runs")
    ap.add_argument("--resume", action="store_true", help="Resume training from checkpoint if available")
    return ap.parse_args()

def main():
    args = parse_args()
    cfg = Config(
        data_dir=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_amp=args.amp,
        num_workers=args.workers,
        run_dir=args.run_dir,
    )

    os.makedirs(cfg.run_dir, exist_ok=True)
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, _ = get_loaders(cfg.data_dir, cfg.batch_size, cfg.num_workers)
    model = CIFAR100CNN(num_classes=cfg.num_classes).to(device)

    opt = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=cfg.cosine_tmax)
    criterion = LabelSmoothingCE(eps=cfg.label_smoothing)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp)

    # ✅ Resume logic
    best_top1 = 0.0
    start_epoch = 1
    if args.resume and os.path.exists(cfg.best_ckpt):
        print(f"Resuming from checkpoint {cfg.best_ckpt}")
        ckpt = torch.load(cfg.best_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        best_top1 = ckpt.get("top1", 0.0)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from epoch {start_epoch} with best top1={best_top1:.2f}%")

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}")
        epoch_start = time.time()
        running_loss = 0.0

        for imgs, labels in pbar:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=cfg.use_amp):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{running_loss / (pbar.n or 1):.4f}")

        sched.step()
        epoch_time = time.time() - epoch_start
        print(f"[Timing] Epoch {epoch} took {epoch_time:.2f}s")

        # Validation
        model.eval()
        val_loss = 0.0
        correct1 = 0.0
        correct5 = 0.0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                with torch.cuda.amp.autocast(enabled=cfg.use_amp):
                    logits = model(imgs)
                    loss = criterion(logits, labels)
                val_loss += loss.item() * imgs.size(0)
                top1, top5 = accuracy(logits, labels, topk=(1,5))
                correct1 += top1.item() * imgs.size(0) / 100.0
                correct5 += top5.item() * imgs.size(0) / 100.0
                total += imgs.size(0)

        val_loss /= total
        top1_acc = 100.0 * (correct1 / total)
        top5_acc = 100.0 * (correct5 / total)

        print(f"[Val] loss: {val_loss:.4f} | top1: {top1_acc:.2f}% | top5: {top5_acc:.2f}%")

        # Save best
        if top1_acc > best_top1:
            best_top1 = top1_acc
            save_path = os.path.join(cfg.run_dir, "best.pt")
            torch.save({
                "model": model.state_dict(),
                "top1": best_top1,
                "epoch": epoch,
                "config": vars(cfg),
            }, save_path)
            print(f"✓ Saved new best to {save_path} (top1={best_top1:.2f}%)")

if __name__ == "__main__":
    main()
