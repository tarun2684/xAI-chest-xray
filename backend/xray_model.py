import torch
import torchxrayvision as xrv
from utils import load_image, preprocess_image

# Load pretrained model ONCE
model = xrv.models.DenseNet(weights="densenet121-res224-all")
model.eval()

def predict(image_path):
    image_pil = load_image(image_path)
    image_tensor = preprocess_image(image_pil)

    with torch.no_grad():
        outputs = model(image_tensor)

    # Convert to probabilities
    probs = torch.sigmoid(outputs).squeeze().numpy()

    # Select few diseases (reduce complexity)
    selected_indices = [2, 4, 7]  # example indices
    labels = ["Effusion", "Pneumonia", "Cardiomegaly"]
    threshold = 0.5  

    results = {}
    for i, label in zip(selected_indices, labels):
        prob = float(probs[i])
    
        results[label] = {
            "probability": round(prob, 3),
            "detected": prob > threshold,
            "index": i
        }
    results = dict(sorted(results.items(), key=lambda x: x[1]["probability"], reverse=True))

    return results, image_tensor, image_pil