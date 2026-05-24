import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import CONFIG
from dataset import get_datasets


def evaluate():
    model_path = CONFIG["MODEL_SAVE_PATH"]
    if not Path(model_path).exists():
        print(f"Model not found at {model_path}. Run train.py first.")
        sys.exit(1)

    print("Loading model...")
    model = tf.keras.models.load_model(model_path)

    class_names_path = CONFIG["CLASS_NAMES_SAVE_PATH"]
    with open(class_names_path) as f:
        class_names = json.load(f)

    print("Loading test dataset...")
    _, _, test_ds, _ = get_datasets()

    all_labels, all_preds = [], []
    for images, labels in test_ds:
        preds = model.predict(images, verbose=0)
        all_preds.extend(np.argmax(preds, axis=1))
        all_labels.extend(np.argmax(labels.numpy(), axis=1))

    eval_dir = Path(CONFIG["EVALUATION_DIR"])
    eval_dir.mkdir(exist_ok=True)

    print("\n=== Classification Report ===")
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print(report)
    with open(eval_dir / "classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.tight_layout()
    cm_path = eval_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=150)
    print(f"Confusion matrix saved to {cm_path}")
    plt.close(fig)

    # Sample prediction grid
    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    sample_images, sample_labels = next(iter(test_ds))
    sample_preds = model.predict(sample_images[:16], verbose=0)
    for i, ax in enumerate(axes.flat):
        if i >= len(sample_images):
            ax.axis("off")
            continue
        img = sample_images[i].numpy().astype("uint8")
        true_label = class_names[np.argmax(sample_labels[i])]
        pred_label = class_names[np.argmax(sample_preds[i])]
        confidence = np.max(sample_preds[i]) * 100
        color = "green" if true_label == pred_label else "red"
        ax.imshow(img)
        ax.set_title(f"T: {true_label}\nP: {pred_label} ({confidence:.1f}%)", color=color, fontsize=8)
        ax.axis("off")
    plt.suptitle("Sample Predictions (green=correct, red=wrong)", fontsize=12)
    plt.tight_layout()
    grid_path = eval_dir / "sample_predictions.png"
    fig.savefig(grid_path, dpi=150)
    print(f"Sample predictions saved to {grid_path}")
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
