# src/finetune.py
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from src.data import make_dataset_from_dir

# Paths
TRAIN_DIR = "data/processed/train"
VAL_DIR = "data/processed/val"
MODEL_SAVE_PATH = "models/mobilenetv2_finetuned.keras"


def plot_history(histories, names, out_path, metric):
    """Plot a metric (and its val_ version) across one or more training phases."""
    plt.figure()
    offset = 0
    for h, name in zip(histories, names):
        n = len(h.history[metric])
        xs = range(offset, offset + n)
        plt.plot(xs, h.history[metric], label=f"Train ({name})")
        plt.plot(xs, h.history["val_" + metric], label=f"Val ({name})")
        offset += n
    plt.legend()
    plt.title(f"{metric.capitalize()} Curve")
    plt.xlabel("Epochs")
    plt.ylabel(metric.capitalize())
    plt.savefig(out_path)
    plt.close()


def fine_tune():
    # CHANGE 1: make sure the models folder exists before saving plots
    os.makedirs("models", exist_ok=True)

    print("📁 Loading datasets...")
    train_ds = make_dataset_from_dir(TRAIN_DIR)
    val_ds = make_dataset_from_dir(VAL_DIR, shuffle=False)

    print("🧠 Building MobileNetV2 model...")
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False, input_shape=(224, 224, 3), weights='imagenet'
    )
    base_model.trainable = False  # freeze base layers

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

    print("🚀 Phase 1: training top layers (frozen base)...")
    history = model.fit(train_ds, validation_data=val_ds, epochs=10)

    # Unfreeze last 40 layers for deeper fine-tuning
    print("🔓 Unfreezing last 40 layers of base model...")
    base_model.trainable = True
    fine_tune_at = len(base_model.layers) - 40
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # CHANGE 2: keep BatchNorm layers frozen (they hurt at small learning rates)
    for layer in base_model.layers[fine_tune_at:]:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-5),
        loss="categorical_crossentropy",
        metrics=['accuracy']
    )

    # CHANGE 3: early stopping + save only the best model
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_loss", save_best_only=True
        ),
    ]

    print("🚀 Phase 2: fine-tuning...")
    history_finetune = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=20,
        callbacks=callbacks
    )

    # CHANGE 4: plots now cover BOTH phases in one curve
    plot_history([history, history_finetune], ["frozen", "fine-tune"],
                 "models/accuracy_plot.png", "accuracy")
    plot_history([history, history_finetune], ["frozen", "fine-tune"],
                 "models/loss_plot.png", "loss")

    model.save(MODEL_SAVE_PATH)
    print(f"✅ Fine-tuned model saved at: {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    fine_tune()