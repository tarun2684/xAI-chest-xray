# Create check_model.py
import torch
import os

def check_model_status():
    model_path = "models/chest_xray_model.pth"
    
    if os.path.exists(model_path):
        print("✅ Model file found!")
        
        # Load and check
        checkpoint = torch.load(model_path, map_location='cpu')
        
        if isinstance(checkpoint, dict):
            print(f"📊 Training Info:")
            print(f"   Epoch: {checkpoint.get('epoch', 'N/A')}")
            print(f"   Loss: {checkpoint.get('loss', 'N/A')}")
            print(f"   Accuracy: {checkpoint.get('accuracy', 'N/A')}")
        else:
            print("⚠️  Model weights found but no training metadata")
    else:
        print("❌ NO MODEL FILE FOUND - Model is using random weights!")
        print(f"   Expected location: {model_path}")
        print("   You need to train the model first.")

if __name__ == "__main__":
    check_model_status()