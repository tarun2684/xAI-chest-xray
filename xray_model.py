import torch
import torchxrayvision as xrv
from PIL import Image
import numpy as np


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 🔥 pretrained medical model
    model = xrv.models.DenseNet(weights="densenet121-res224-all")

    model = model.to(device)
    model.eval()

    print("✅ Loaded TorchXRayVision model")

    return model, device


def preprocess_image(image_path):
    img = Image.open(image_path).convert("L")

    original_image = img.copy()

    # 🔥 Step 1: Center crop to square
    width, height = img.size
    min_dim = min(width, height)

    left = (width - min_dim) // 2
    top = (height - min_dim) // 2
    right = left + min_dim
    bottom = top + min_dim

    img = img.crop((left, top, right, bottom))

    # 🔥 Step 2: Resize to 224x224
    img = img.resize((224, 224))

    # Convert to numpy
    img = np.array(img)

    # Normalize (torchxrayvision)
    img = xrv.datasets.normalize(img, 255)

    # Add channel + batch
    img = img[None, :, :]
    img = torch.from_numpy(img).unsqueeze(0).float()

    return img, original_image


def predict(model, image_tensor, device):
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        outputs = model(image_tensor)[0].cpu().numpy()

    diseases = model.pathologies

    predictions = {
        disease: float(prob)
        for disease, prob in zip(diseases, outputs)
    }

    return predictions


def process_predictions(predictions):
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)

    # 🔥 use built-in "No Finding"
    if predictions.get("No Finding", 0) > 0.6:
        return {"type": "Normal"}

    detected = [(d, p) for d, p in sorted_preds if p > 0.5]

    return {
        "type": "Diseased",
        "diseases": detected[:3]
    }