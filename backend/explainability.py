
import torch
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

def generate_gradcam(model, input_tensor, original_image, target_index):
    
    # IMPORTANT: choose correct layer
    target_layer = model.features[-1]

    cam = GradCAM(model=model, target_layers=[target_layer])

    grayscale_cam = cam(input_tensor=input_tensor, targets=None)

    cam_image = grayscale_cam[0]

    # Convert original image to numpy
    original_image = np.array(original_image.resize((224, 224))) / 255.0
    # Convert grayscale → 3 channel
    if len(original_image.shape) == 2:
        original_image = np.stack([original_image]*3, axis=-1)

    heatmap = show_cam_on_image(original_image, cam_image, use_rgb=True)

    # Save heatmap
    heatmap_path = "heatmaps/output.jpg"
    cv2.imwrite(heatmap_path, heatmap)

    return heatmap_path