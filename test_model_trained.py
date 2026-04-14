# Create test_model_trained.py
from xray_model import load_model, preprocess_image, predict
import torch

def test_if_trained():
    """Test if model gives consistent predictions"""
    print("Testing model training status...\n")
    
    # Load model
    model, device = load_model()
    
    # Create a dummy image
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Get predictions twice
    with torch.no_grad():
        output1 = torch.sigmoid(model(dummy_input)).cpu().numpy()
        output2 = torch.sigmoid(model(dummy_input)).cpu().numpy()
    
    # Check if identical (untrained models give random results each time)
    if torch.allclose(torch.tensor(output1), torch.tensor(output2)):
        print("✅ Model is in evaluation mode (predictions are consistent)")
        
        # Check if predictions look random
        avg_pred = output1.mean()
        if 0.4 < avg_pred < 0.6:
            print("⚠️  WARNING: Predictions average around 0.5")
            print("   This suggests UNTRAINED/RANDOM weights")
            print(f"   Average prediction: {avg_pred:.4f}")
            return False
        else:
            print("✅ Predictions look trained (not centered at 0.5)")
            return True
    else:
        print("❌ Model predictions are inconsistent - something is wrong!")
        return False

if __name__ == "__main__":
    is_trained = test_if_trained()
    if not is_trained:
        print("\n🔴 MODEL IS NOT TRAINED - Train it before using!")