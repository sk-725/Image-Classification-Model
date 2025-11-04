# CIFAR-100 Classifier (PyTorch)

## Quickstart

```bash
# (recommended) create venv
python -m venv .venv
# Win: .venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

pip install -r requirements.txt

# Train (auto-downloads CIFAR-100 into ./data)
python -m src.train --data ./data --epochs 60 --batch-size 128 --amp

# Evaluate best checkpoint
python -m src.eval --data ./data --ckpt runs/best.pt

# Export ONNX for serving later
python -m src.export_onnx --ckpt runs/best.pt --out runs/model.onnx

# Local inference on an image (32x32 or larger)
python -m src.infer --ckpt runs/best.pt --image path/to/image.png
