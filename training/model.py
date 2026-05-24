import tensorflow as tf
from config import CONFIG


def build_model(num_classes: int, dropout_rate: float) -> tf.keras.Model:
    base_model = tf.keras.applications.EfficientNetB0(
        weights="imagenet",
        include_top=False,
        input_shape=(*CONFIG["IMG_SIZE"], 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*CONFIG["IMG_SIZE"], 3))
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dropout(dropout_rate / 2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["INITIAL_LR"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def unfreeze_for_fine_tuning(model: tf.keras.Model, base_model: tf.keras.Model, num_layers: int = 30):
    base_model.trainable = True
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["FINE_TUNE_LR"]),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
