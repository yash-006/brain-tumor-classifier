# src/data.py
import tensorflow as tf

IMG_SIZE = (224, 224)
BATCH_SIZE = 16  # lower this if you hit OOM

import os

# Define dataset directories
BASE_DATA_DIR = os.path.join("data", "processed")
TRAIN_DIR = os.path.join(BASE_DATA_DIR, "train")
VAL_DIR = os.path.join(BASE_DATA_DIR, "val")

# Standard parameters for image processing
IMG_SIZE = 224
BATCH_SIZE = 32

def make_dataset_from_dir(data_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True):
    """
    Create tf.data.Dataset from a directory with class subfolders.
    Forces color_mode='rgb' so every image has 3 channels.
    """
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=shuffle,
        color_mode="rgb"   # <--- force 3 channels here
    )

    # normalize to [0,1]
    def _map_fn(x, y):
        x = tf.cast(x, tf.float32) / 255.0
        return x, y

    ds = ds.map(_map_fn, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds
