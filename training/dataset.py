import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from config import CONFIG


def get_datasets():
    img_size = CONFIG["IMG_SIZE"]
    batch_size = CONFIG["BATCH_SIZE"]
    seed = CONFIG["SEED"]
    data_dir = CONFIG["DATA_DIR"]

    # Carve out 10% test set first
    full_train = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=CONFIG["TEST_SPLIT"],
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=None,
        label_mode="categorical",
        shuffle=True,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=CONFIG["TEST_SPLIT"],
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=None,
        label_mode="categorical",
        shuffle=False,
    )

    # From the 90%, split 80/20 → train/val
    val_fraction = CONFIG["VALIDATION_SPLIT"]
    total = tf.data.experimental.cardinality(full_train).numpy()
    val_size = int(total * val_fraction)
    train_size = total - val_size

    full_train_shuffled = full_train.shuffle(buffer_size=total, seed=seed, reshuffle_each_iteration=False)
    train_ds_raw = full_train_shuffled.take(train_size)
    val_ds_raw = full_train_shuffled.skip(train_size)

    class_names = tf.keras.utils.image_dataset_from_directory(
        data_dir, validation_split=None, seed=seed,
        image_size=img_size, batch_size=None, label_mode="categorical",
    ).class_names

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal_and_vertical"),
        tf.keras.layers.RandomRotation(0.2),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augmentation")

    def apply_augment_and_preprocess(image, label):
        image = augmentation(image, training=True)
        image = preprocess_input(image)
        return image, label

    def apply_preprocess(image, label):
        image = preprocess_input(image)
        return image, label

    train_ds = (
        train_ds_raw
        .map(apply_augment_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        val_ds_raw
        .map(apply_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )
    test_ds = (
        test_ds
        .map(apply_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .cache()
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds, test_ds, class_names
