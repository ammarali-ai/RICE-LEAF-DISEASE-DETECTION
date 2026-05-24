"""
Train MobileNetV2 on the Kaggle Rice Leaf Diseases dataset.
Dataset: https://www.kaggle.com/datasets/vbookshelf/rice-leaf-diseases
3 classes: Bacterial leaf blight, Brown spot, Leaf smut

Usage:
    python train.py --data-dir data --epochs 20 --output model.h5
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (
    Dense, Dropout, GlobalAveragePooling2D, Input
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator


IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42


def build_model(num_classes: int) -> tf.keras.Model:
    base = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = False

    inputs = Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer=RMSprop(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def create_generators(data_dir: str):
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        rotation_range=30,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        validation_split=0.2,
    )
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="training",
        seed=SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        seed=SEED,
        shuffle=False,
    )
    return train_gen, val_gen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--output", default="../backend/model.h5", help="Output path for model.h5")
    args = parser.parse_args()

    print(f"Loading data from: {args.data_dir}")
    train_gen, val_gen = create_generators(args.data_dir)

    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Class index mapping: {train_gen.class_indices}")

    model = build_model(num_classes)
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            "best_checkpoint.h5", monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    print(f"\nTraining for {args.epochs} epochs...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))
    print(f"\nModel saved to: {output_path}")

    class_names_path = output_path.parent / "class_names.json"
    with open(class_names_path, "w") as f:
        json.dump(class_names, f)
    print(f"Class names saved to: {class_names_path}")

    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"\nFinal validation accuracy: {val_acc:.4f}")


if __name__ == "__main__":
    main()
