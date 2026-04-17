import os
import matplotlib.pyplot as plt

TRAIN_DIR = "data/processed/train"

classes = os.listdir(TRAIN_DIR)
counts = []

for cls in classes:
    path = os.path.join(TRAIN_DIR, cls)
    counts.append(len(os.listdir(path)))

# Plot
plt.bar(classes, counts)
plt.title("Class Distribution")
plt.xlabel("Classes")
plt.ylabel("Number of Images")
plt.savefig("models/class_distribution.png")

print("✅ Class distribution plot saved in models/")