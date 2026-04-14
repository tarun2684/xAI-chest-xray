"""
Explainable AI Methods: Grad-CAM, LIME, and Integrated Gradients
"""

import torch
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
import torchxrayvision as xrv


def normalize_image(img):
    img = img - img.min()
    img = img / (img.max() + 1e-10)
    return img


# ===================== GRAD-CAM =====================
def generate_gradcam(model, image_tensor, original_image, device, target_class=None):

    target_layers = [model.features[-1]]

    cam = GradCAM(model=model, target_layers=target_layers)

    image_tensor = image_tensor.to(device)
    grayscale_cam = cam(input_tensor=image_tensor, targets=None)[0]

    # Prepare image
    img = np.array(original_image)

    # Convert grayscale → RGB
    if len(img.shape) == 2:
        img = np.stack([img, img, img], axis=-1)

    # Resize to match CAM
    img = cv2.resize(img, (224, 224))

    img = img.astype(np.float32) / 255.0

    visualization = show_cam_on_image(img, grayscale_cam, use_rgb=True)

    return array_to_base64(visualization)


# ===================== LIME (FIXED) =====================
def generate_lime_explanation(model, image_path, device, num_samples=100):

    # 🔥 Load image
    image = Image.open(image_path).convert("RGB")
    image = image.resize((224, 224))
    image_np = np.array(image)

    # 🔥 Prediction function (FIXED)
    def predict_fn(images):
        images = np.array(images)

        # Convert RGB → grayscale
        images_gray = images.mean(axis=3)  # (N, H, W)

        # Normalize
        images_gray = xrv.datasets.normalize(images_gray, 255)

        # Add channel dimension → (N,1,H,W)
        batch = torch.from_numpy(images_gray).unsqueeze(1).float().to(device)

        with torch.no_grad():
            outputs = torch.sigmoid(model(batch))

        return outputs.cpu().numpy()

    # LIME explainer
    explainer = lime_image.LimeImageExplainer()

    explanation = explainer.explain_instance(
        image_np,
        predict_fn,
        top_labels=3,
        hide_color=0,
        num_samples=num_samples
    )

    temp, mask = explanation.get_image_and_mask(
        explanation.top_labels[0],
        positive_only=False,
        num_features=10,
        hide_rest=False
    )

    img_boundry = mark_boundaries(temp / 255.0, mask)

    return array_to_base64(img_boundry)


# ===================== INTEGRATED GRADIENTS =====================
def generate_integrated_gradients(model, image_tensor, device, target_class=0):

    image_tensor = image_tensor.to(device)
    image_tensor.requires_grad = True

    ig = IntegratedGradients(model)

    baseline = torch.zeros_like(image_tensor).to(device)

    attributions = ig.attribute(
        image_tensor,
        baseline,
        target=target_class,
        n_steps=50
    )

    attributions = attributions.squeeze().cpu().detach().numpy()

    # If grayscale → no transpose needed
    if len(attributions.shape) == 2:
        attr_map = attributions
    else:
        attributions = np.transpose(attributions, (1, 2, 0))
        attr_map = np.sum(np.abs(attributions), axis=2)

    attr_map = normalize_image(attr_map)

    return array_to_base64(attr_map, cmap='hot')


# ===================== BASE64 =====================
def array_to_base64(arr, cmap='jet'):

    plt.figure(figsize=(6, 6))

    if len(arr.shape) == 2:
        plt.imshow(arr, cmap=cmap)
    else:
        plt.imshow(arr)

    plt.axis('off')
    plt.tight_layout(pad=0)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0, dpi=100)
    plt.close()
    buf.seek(0)

    return base64.b64encode(buf.read()).decode('utf-8')


# ===================== TEST =====================
if __name__ == "__main__":
    from xray_model import load_model, preprocess_image

    print("Explainability methods loaded successfully")