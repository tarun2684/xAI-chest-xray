"""
Model Definition and Utilities
"""
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np

# Disease classes we'll detect
DISEASES = [
    'Atelectasis',
    'Cardiomegaly',
    'Effusion',
    'Infiltration',
    'Mass',
    'Nodule',
    'Pneumonia',
    'Pneumothorax'
]

class ChestXRayModel(nn.Module):
    """
    Multi-label chest X-ray classification model
    Uses DenseNet121 as backbone
    """
    def __init__(self, num_classes=8):
        super(ChestXRayModel, self).__init__()
        
        # Load pre-trained DenseNet121
        self.densenet = models.densenet121(pretrained=True)
        
        # Replace classifier for our task
        num_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.densenet(x)

# Image preprocessing pipeline
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def load_model(model_path=None):
    """
    Load the model (with pretrained weights if available)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ChestXRayModel(num_classes=len(DISEASES))
    
    if model_path and os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print("Using randomly initialized model (for demo purposes)")
    
    model = model.to(device)
    model.eval()
    return model, device

def preprocess_image(image_path):
    """
    Load and preprocess image for model input
    
    Args:
        image_path: Path to image file
    
    Returns:
        Preprocessed tensor and original PIL image
    """
    image = Image.open(image_path)
    
    # Convert grayscale to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Keep original for visualization
    original_image = image.copy()
    
    # Transform for model
    image_tensor = transform(image).unsqueeze(0)
    
    return image_tensor, original_image

def predict(model, image_tensor, device):
    """
    Make prediction on image
    
    Returns:
        Dictionary of disease probabilities
    """
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.sigmoid(outputs).cpu().numpy()[0]
    
    # Create dictionary of results
    predictions = {
        disease: float(prob)
        for disease, prob in zip(DISEASES, probabilities)
    }
    
    return predictions

# For testing
if __name__ == "__main__":
    import os
    model, device = load_model()
    print(f"Model loaded successfully on {device}")
    print(f"Number of diseases: {len(DISEASES)}")