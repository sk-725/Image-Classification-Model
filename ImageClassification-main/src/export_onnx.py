import argparse, torch
from .models.cifar_cnn import CIFAR100CNN

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, default="runs/model.onnx")
    return ap.parse_args()

def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CIFAR100CNN().to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    dummy = torch.randn(1, 3, 32, 32, device=device)
    torch.onnx.export(
        model, dummy, args.out,
        input_names=["images"], output_names=["logits"],
        dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13
    )
    print(f"Exported ONNX to {args.out}")

if __name__ == "__main__":
    main()
