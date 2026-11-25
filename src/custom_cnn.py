# src/custom_cnn.py
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from src.data import make_dataset_from_dir, TRAIN_DIR, VAL_DIR, IMG_SIZE

# --- Load datasets (augmentation is already applied inside data.py for training) ---
print("📁 Loading datasets...")
train_ds = make_dataset_from_dir(TRAIN_DIR)
val_ds = make_dataset_from_dir(VAL_DIR, shuffle=False)


def bn():
    # CHANGE 1: lower momentum so BatchNorm statistics settle quickly
    return layers.BatchNormalization(momentum=0.9)


# --- Build a modest custom CNN ---
def build_custom_cnn(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=4):
    inputs = layers.Input(shape=input_shape)

    # CHANGE 2: no augmentation layer here (data.py already augments training data)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = bn()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = bn()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = bn()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name="custom_cnn")


model = build_custom_cnn()
model.summary()

# CHANGE 3: higher learning rate (1e-3) for a small model trained from scratch
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

os.makedirs("models", exist_ok=True)
checkpoint_path = "models/custom_cnn.keras"
callbacks = [
    EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True, verbose=1),
    ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )
]

# --- Train ---
print("🚀 Training custom CNN model...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=40,
    callbacks=callbacks
)

# Accuracy Plot
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.legend()
plt.title('Custom CNN Accuracy Curve')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.savefig("models/custom_cnn_accuracy_plot.png")
plt.close()

# Loss Plot
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.legend()
plt.title('Custom CNN Loss Curve')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.savefig("models/custom_cnn_loss_plot.png")
plt.close()

print(f"✅ Custom CNN model saved at: {checkpoint_path}")

# --- Evaluate + diagnostic ---
val_loss, val_acc = model.evaluate(val_ds, verbose=0)
train_loss, train_acc = model.evaluate(train_ds, verbose=0)
print(f"🎯 Validation Accuracy: {val_acc * 100:.2f}%")
print(f"📊 Train Accuracy (inference mode): {train_acc * 100:.2f}%")
if train_acc > 0.6 and val_acc < 0.4:
    print("⚠️ Train is good but validation is bad -> pipeline/BatchNorm mismatch. Send me this output.")