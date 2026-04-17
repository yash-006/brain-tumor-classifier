import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from src.data import make_dataset_from_dir, IMG_SIZE, BATCH_SIZE
from src.model import build_transfer_model

# Paths
TRAIN_DIR = "data/processed/train"
VAL_DIR = "data/processed/val"
MODEL_SAVE_PATH = "models/mobilenetv2_finetuned.keras"

def fine_tune():
    # Load datasets
    print("📁 Loading datasets...")
    train_ds = make_dataset_from_dir(TRAIN_DIR)
    val_ds = make_dataset_from_dir(VAL_DIR, shuffle=False)

    # Build base model (MobileNetV2)
    print("🧠 Building MobileNetV2 model...")
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False, input_shape=(224, 224, 3), weights='imagenet'
    )
    base_model.trainable = False  # freeze base layers

    # Add custom top layers
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(4, activation='softmax')  # 4 brain tumor classes
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=['accuracy']
    )

    print("🚀 Starting fine-tuning training (frozen base)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )

    # Accuracy Plot
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.savefig("models/accuracy_plot.png")
    plt.clf()

    # Loss Plot
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.legend()
    plt.title('Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.savefig("models/loss_plot.png")

    # Unfreeze top layers of base model for deeper fine-tuning
    print("🔓 Unfreezing base model for deep fine-tuning...")
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 40  # fine-tune last 40 layers
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=['accuracy']
    )

    print("🚀 Continuing fine-tuning (unfrozen top 40 layers)...")
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.save(MODEL_SAVE_PATH)
    print(f"✅ Fine-tuned model saved at: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    fine_tune()
