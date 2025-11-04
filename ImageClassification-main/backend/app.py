from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms
import torch, io

# ---- your model + utils ----
from src.models.cifar_cnn import CIFAR100CNN
from src.data import CIFAR100_MEAN, CIFAR100_STD

CLASSES = [
"apple","aquarium_fish","baby","bear","beaver","bed","bee","beetle","bicycle","bottle","bowl","boy",
"bridge","bus","butterfly","camel","can","castle","caterpillar","cattle","chair","chimpanzee","clock",
"cloud","cockroach","couch","crab","crocodile","cup","dinosaur","dolphin","elephant","flatfish","forest",
"fox","girl","hamster","house","kangaroo","keyboard","lamp","lawn_mower","leopard","lion","lizard","lobster",
"man","maple_tree","motorcycle","mountain","mouse","mushroom","oak_tree","orange","orchid","otter","palm_tree",
"pear","pickup_truck","pine_tree","plain","plate","poppy","porcupine","possum","rabbit","raccoon","ray","road",
"rocket","rose","sea","seal","shark","shrew","skunk","skyscraper","snail","snake","spider","squirrel","streetcar",
"sunflower","sweet_pepper","table","tank","telephone","television","tiger","tractor","train","trout","tulip",
"turtle","wardrobe","whale","willow_tree","wolf","woman","worm"
]

app = FastAPI(title="CIFAR-100 Classifier")

# allow local file:// site to call API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

# ---- load model once ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CIFAR100CNN().to(device)
ckpt = torch.load("runs/best.pt", map_location=device)
model.load_state_dict(ckpt["model"])
model.eval()

tfms = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
])

@app.get("/")
def root():
    return {"message": "CIFAR-100 API is running", "device": device.type, "classes": len(CLASSES)}

@app.get("/labels")
def labels():
    return {"classes": CLASSES}

@app.post("/predict")
async def predict(file: UploadFile = File(...), topk: int = 5):
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = tfms(img).unsqueeze(0).to(device)

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
        probs = model(x).softmax(dim=1).squeeze(0)

    topk = max(1, min(topk, len(CLASSES)))
    conf, idx = torch.topk(probs, topk)

    return {
        "topk": [
            {"class": CLASSES[i], "confidence": float(c)}
            for c, i in zip(conf.tolist(), idx.tolist())
        ]
    }
