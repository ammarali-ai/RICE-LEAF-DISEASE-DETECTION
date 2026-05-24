import io
import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

IMG_SIZE = (224, 224)
MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB


class RiceLeafPredictor:
    def __init__(self, model_path: str, class_names_path: str):
        import tensorflow as tf  # deferred import to avoid slow startup in non-ML contexts

        model_file = Path(model_path)
        if not model_file.exists():
            logger.critical("Model file not found at %s. Run training/train.py first.", model_path)
            self.model = None
            self.class_names = []
            return

        logger.info("Loading model from %s ...", model_path)
        self.model = tf.keras.models.load_model(str(model_file))
        logger.info("Model loaded successfully.")

        cn_path = Path(class_names_path)
        if cn_path.exists():
            with open(cn_path) as f:
                self.class_names = json.load(f)
        else:
            self.class_names = ["Bacterial leaf blight", "Brown spot", "Leaf smut"]
            logger.warning("class_names.json not found, using defaults: %s", self.class_names)

    def predict(self, image_bytes: bytes) -> dict:
        if self.model is None:
            raise RuntimeError("Model is not loaded. Run training/train.py first.")

        if len(image_bytes) > MAX_FILE_BYTES:
            raise ValueError(f"File too large ({len(image_bytes) / 1e6:.1f} MB). Max is 10 MB.")

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        w, h = image.size
        if w < 50 or h < 50:
            raise ValueError(f"Image too small ({w}x{h}). Minimum is 50x50 pixels.")

        image = image.resize(IMG_SIZE, Image.LANCZOS)
        arr = np.array(image, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        preds = self.model.predict(arr, verbose=0)[0]
        pred_idx = int(np.argmax(preds))
        confidence = float(preds[pred_idx])
        all_confidences = {name: float(preds[i]) for i, name in enumerate(self.class_names)}

        return {
            "disease": self.class_names[pred_idx],
            "confidence": confidence,
            "all_confidences": all_confidences,
        }
