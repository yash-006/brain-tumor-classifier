# src/model.py
import tensorflow as tf

def build_custom_cnn(input_shape=(224,224,3), num_classes=3):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1./255)(inputs)

    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPool2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="custom_cnn")
    return model

def build_transfer_model(base_name="EfficientNetB0", input_shape=(224,224,3), num_classes=3, freeze_base=True):
    """
    Build a transfer-learning model while forcing the base to use a 3-channel input tensor.
    This avoids shape-mismatch when loading ImageNet weights if the dataset contains grayscale images.
    """
    import tensorflow as tf

    # create an explicit Input tensor with 3 channels (this forces the application to build with 3 channels)
    inputs = tf.keras.Input(shape=input_shape)

    if base_name == "MobileNetV2":
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
        # build base with explicit input tensor
        base = tf.keras.applications.MobileNetV2(include_top=False, weights='imagenet',
                                                 input_tensor=inputs, input_shape=input_shape)
    else:
        preprocess = tf.keras.applications.efficientnet.preprocess_input
        base = tf.keras.applications.EfficientNetB0(include_top=False, weights=None,
                                            input_tensor=inputs, input_shape=input_shape)

    # apply preprocessing to the raw inputs (preprocess expects values in [0,255] typically)
    x = preprocess(inputs)
    base.trainable = not freeze_base

    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)

    model = tf.keras.Model(inputs, outputs, name=f"{base_name}_transfer")
    return model

