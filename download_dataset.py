from datasets import load_dataset

# Load the dataset
dataset = load_dataset("alkzar90/NIH-Chest-X-ray-dataset")

# Check what splits are available
print(dataset)

# Access the training split
train_data = dataset["train"]

# View one sample
print(train_data[0])
