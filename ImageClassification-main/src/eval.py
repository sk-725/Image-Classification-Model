import argparse, torch
from .data import get_loaders
from .models.cifar_cnn import CIFAR100CNN
from .utils import accuracy

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="./data")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true")
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = get_loaders(args.data, args.batch_size, args.workers)
    model = CIFAR100CNN().to(device)

    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    total, correct1, correct5 = 0, 0.0, 0.0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(imgs)
            top1, top5 = accuracy(logits, labels, topk=(1,5))
            b = imgs.size(0)
            total += b
            correct1 += (top1.item() / 100.0) * b
            correct5 += (top5.item() / 100.0) * b

    print(f"[Test] top1: {100.0 * correct1/total:.2f}% | top5: {100.0 * correct5/total:.2f}%")

if __name__ == "__main__":
    main()
