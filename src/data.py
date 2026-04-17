# src/data.py
import tensorflow as tf
import os

# -----------------------------
# CONFIG
# -----------------------------
IMG_SIZE = 224
BATCH_SIZE = 32

BASE_DATA_DIR = os.path.join("data", "processed")
TRAIN_DIR = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR = os.path.join(BASE_DATA_DIR, "val")

# -----------------------------
# DATA AUGMENTATION (NEW ✅)
# -----------------------------
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1),
])

# -----------------------------
# DATASET FUNCTION
# -----------------------------
def make_dataset_from_dir(data_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True):
    """
    Create tf.data.Dataset from directory with preprocessing + augmentation.
    """

    ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=(img_size, img_size),
        batch_size=batch_size,
        shuffle=shuffle,
        color_mode="rgb"
    )

    # -----------------------------
    # PREPROCESS + AUGMENTATION
    # -----------------------------
    def _map_fn(x, y):
        x = tf.cast(x, tf.float32) / 255.0

        # Apply augmentation ONLY on training data
        if shuffle:
            x = data_augmentation(x)

        return x, y

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)

    return ds