# src/custom_cnn.py
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.data import make_dataset_from_dir, TRAIN_DIR, VAL_DIR, IMG_SIZE, BATCH_SIZE

# 🧠 Data augmentation to improve generalization
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
    layers.RandomContrast(0.1),
], name="data_augmentation")

# --- Load datasets ---
print("📁 Loading datasets...")
train_ds = make_dataset_from_dir(TRAIN_DIR)
val_ds = make_dataset_from_dir(VAL_DIR, shuffle=False)

# --- Build a modest custom CNN (smaller, more stable) ---
def build_custom_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=4):
    inputs = layers.Input(shape=input_shape)
    x = data_augmentation(inputs)

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Use global pooling instead of Flatten (far fewer params)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = models.Model(inputs, outputs, name="custom_cnn")
    return model

model = build_custom_cnn()
model.summary()

# --- Compile: use categorical_crossentropy because labels are one-hot (label_mode="categorical") ---
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# --- Callbacks & save path ---
os.makedirs("models", exist_ok=True)
checkpoint_path = "models/custom_cnn.keras"
callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
    ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    )
]

# --- Train ---
print("🚀 Training custom CNN model...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=callbacks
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

print(f"✅ Custom CNN model saved at: {checkpoint_path}")

# --- Evaluate ---
val_loss, val_acc = model.evaluate(val_ds)
print(f"🎯 Validation Accuracy: {val_acc * 100:.2f}%")
