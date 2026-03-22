"""
Explainable AI Methods: Grad-CAM, LIME, and Integrated Gradients
"""
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from lime import lime_image
from skimage.segmentation import mark_boundaries
from captum.attr import IntegratedGradients
import io
import base64

def normalize_image(img):
    """Normalize image to 0-1 range"""
    img = img - img.min()
    img = img / (img.max() + 1e-10)
    return img

def generate_gradcam(model, image_tensor, original_image, device, target_class=None):
    """
    Generate Grad-CAM visualization
    
    Args:
        model: PyTorch model
        image_tensor: Preprocessed image tensor
        original_image: Original PIL image
        device: torch device
        target_class: Target class index (if None, uses highest prediction)
    
    Returns:
        base64 encoded image string
    """
    # Target the last convolutional layer
    target_layers = [model.densenet.features[-1]]
    
    # Create GradCAM object
    cam = GradCAM(model=model, target_layers=target_layers)
    
    # Generate CAM
    image_tensor = image_tensor.to(device)
    grayscale_cam = cam(input_tensor=image_tensor, targets=None)
    grayscale_cam = grayscale_cam[0, :]
    
    # Prepare original image
    img = np.array(original_image.resize((224, 224))) / 255.0
    
    # Overlay CAM on image
    visualization = show_cam_on_image(img, grayscale_cam, use_rgb=True)
    
    # Convert to base64
    return array_to_base64(visualization)

def generate_lime_explanation(model, image_path, device, num_samples=100):
    """
    Generate LIME explanation
    
    Args:
        model: PyTorch model
        image_path: Path to image
        device: torch device
        num_samples: Number of samples for LIME
    
    Returns:
        base64 encoded image string
    """
    from model import transform
    
    # Prediction function for LIME
    def predict_fn(images):
        # Convert images to tensors
        batch = torch.stack([
            transform(Image.fromarray(img.astype('uint8'))) 
            for img in images
        ])
        batch = batch.to(device)
        
        with torch.no_grad():
            outputs = torch.sigmoid(model(batch))
        
        return outputs.cpu().numpy()
    
    # Load and prepare image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image.resize((224, 224)))
    
    # Create LIME explainer
    explainer = lime_image.LimeImageExplainer()
    
    # Generate explanation
    explanation = explainer.explain_instance(
        image_array,
        predict_fn,
        top_labels=3,
        hide_color=0,
        num_samples=num_samples
    )
    
    # Get mask for top label
    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=False,
        num_features=10,
        hide_rest=False
    )
    
    # Create visualization
    img_boundry = mark_boundaries(temp / 255.0, mask)
    
    return array_to_base64(img_boundry)

def generate_integrated_gradients(model, image_tensor, device, target_class=0):
    """
    Generate Integrated Gradients attribution
    
    Args:
        model: PyTorch model
        image_tensor: Preprocessed image tensor
        device: torch device
        target_class: Target class index
    
    Returns:
        base64 encoded image string
    """
    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad = True
    
    # Create IntegratedGradients object
    ig = IntegratedGradients(model)
    
    # Create baseline (black image)
    baseline = torch.zeros_like(image_tensor).to(device)
    
    # Calculate attributions
    attributions = ig.attribute(
        image_tensor,
        baseline,
        target=target_class,
        n_steps=50
    )
    
    # Process attributions
    attributions = attributions.squeeze().cpu().detach().numpy()
    attributions = np.transpose(attributions, (1, 2, 0))
    
    # Sum across channels and take absolute value
    attributions = np.sum(np.abs(attributions), axis=2)
    
    # Normalize
    attributions = normalize_image(attributions)
    
    return array_to_base64(attributions, cmap='hot')

def array_to_base64(arr, cmap='jet'):
    """
    Convert numpy array to base64 encoded PNG
    
    Args:
        arr: Numpy array (image)
        cmap: Matplotlib colormap
    
    Returns:
        base64 encoded string
    """
    plt.figure(figsize=(6, 6))
    
    if len(arr.shape) == 2:  # Grayscale
        plt.imshow(arr, cmap=cmap)
    else:  # RGB
        plt.imshow(arr)
    
    plt.axis('off')
    plt.tight_layout(pad=0)
    
    # Save to bytes
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, dpi=100)
    plt.close()
    buf.seek(0)
    
    # Encode to base64
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    
    return img_base64

# For testing
if __name__ == "__main__":
    from model import load_model, preprocess_image
    
    print("Explainability methods loaded successfully")
    print("Available methods: Grad-CAM, LIME, Integrated Gradients")