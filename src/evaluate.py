# src/evaluate.py
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import make_dataset_from_dir

MODEL_PATH = "models/mobilenetv2_finetuned.keras"
TEST_DIR = "data/raw/test"

def evaluate():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    test_ds = make_dataset_from_dir(TEST_DIR, shuffle=False)

    # gather predictions and labels
    y_true = []
    y_pred = []
    class_names = sorted([d for d in os.listdir(TEST_DIR) if os.path.isdir(os.path.join(TEST_DIR, d))])

    for x, y in test_ds:
        preds = model.predict(x)
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    print("Overall accuracy:", accuracy_score(y_true, y_pred))
    print("\nClassification report:\n")
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (test)")
    plt.tight_layout()
    plt.savefig("models/confusion_matrix_test.png")
    print("\nSaved confusion matrix to models/confusion_matrix_test.png")
    plt.show()

if __name__ == "__main__":
    evaluate()
