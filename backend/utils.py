from PIL import Image
import torchvision.transforms as transforms

def load_image(image_path):
    image = Image.open(image_path).convert("L")
    return image

def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    img = transform(image)

    img = img * 255 
    return transform(image).unsqueeze(0)