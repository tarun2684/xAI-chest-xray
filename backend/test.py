from xray_model import predict
from explainability import generate_gradcam
from xray_model import model

results, tensor, image = predict("test_xray.jpg")

# get top disease
top_disease = list(results.values())[0]
target_index = top_disease["index"]

heatmap_path = generate_gradcam(model, tensor, image, target_index)

print(results)
print("Heatmap saved at:", heatmap_path)