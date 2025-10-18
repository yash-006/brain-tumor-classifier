# src/train.py
import tensorflow as tf
import os
from src.data import IMG_SIZE, BATCH_SIZE
from src.model import build_transfer_model, build_custom_cnn

# Paths - using pre-split folders you have
TRAIN_DIR = "data/raw/train"
VALID_DIR = "data/raw/valid"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "efficientnet_top.h5")

# training hyperparams
EPOCHS = 20
LEARNING_RATE = 1e-4

def make_dataset_from_dir(data_dir, img_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=True):
    """Create a tf.data.Dataset from a directory that already has class subfolders."""
    ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="categorical",
        image_size=img_size,
        batch_size=batch_size,
        shuffle=shuffle
    )
    # normalize
    normalizer = tf.keras.layers.Rescaling(1./255)
    ds = ds.map(lambda x, y: (normalizer(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.cache().prefetch(buffer_size=tf.data.AUTOTUNE)
    return ds

def train_model():
    # create datasets
    train_ds = make_dataset_from_dir(TRAIN_DIR, shuffle=True)
    val_ds = make_dataset_from_dir(VALID_DIR, shuffle=False)

    # determine number of classes from the dataset
    for _, y in train_ds.take(1):
        num_classes = int(y.shape[-1])
        break

    # print class names (inferred by Keras)
    try:
        class_names = train_ds.class_names
    except AttributeError:
        # fallback: read folder names directly
        class_names = sorted([d for d in os.listdir(TRAIN_DIR) if os.path.isdir(os.path.join(TRAIN_DIR, d))])
    print("Classes:", class_names)
    print("Num classes:", num_classes)

    # build model (transfer learning recommended)
    model = build_transfer_model(base_name="MobileNetV2", input_shape=(224,224,3),
                             num_classes=num_classes, freeze_base=True)

    # compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    # callbacks
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint("models/mobilenetv2_finetuned.keras", save_best_only=True, monitor="val_loss"),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1)
    ]

    # train
    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
    print("Training finished. Best model saved to:", MODEL_PATH)
    return history

if __name__ == "__main__":
    train_model()
