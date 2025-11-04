import argparse, torch
from PIL import Image
from torchvision import transforms
from .models.cifar_cnn import CIFAR100CNN
from .data import CIFAR100_MEAN, CIFAR100_STD

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--image", type=str, required=True)
    ap.add_argument("--topk", type=int, default=5)
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CIFAR100CNN().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tfms = transforms.Compose([
        transforms.Resize((32,32)),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])

    img = Image.open(args.image).convert("RGB")
    x = tfms(img).unsqueeze(0).to(device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        logits = model(x)
        probs = logits.softmax(dim=1)

    topk = min(args.topk, probs.size(1))
    conf, idx = probs.topk(topk, dim=1)
    conf = conf.squeeze(0).tolist()
    idx  = idx.squeeze(0).tolist()

    # class names from torchvision
    from torchvision.datasets import CIFAR100
    classes = CIFAR100(root=".", download=True).classes

    print("Top predictions:")
    for c, i in zip(conf, idx):
        print(f"{classes[i]}: {c*100:.2f}%")

if __name__ == "__main__":
    main()
