from pathlib import Path

BASE_DIR = Path(__file__).parent

CONFIG = {
    "DATA_DIR": str(BASE_DIR / "data"),
    "MODEL_SAVE_PATH": str(BASE_DIR / "../backend/models/rice_disease_model.keras"),
    "CLASS_NAMES_SAVE_PATH": str(BASE_DIR / "../backend/models/class_names.json"),
    "EVALUATION_DIR": str(BASE_DIR / "evaluation"),
    "IMG_SIZE": (224, 224),
    "BATCH_SIZE": 32,
    "INITIAL_EPOCHS": 15,
    "FINE_TUNE_EPOCHS": 20,
    "INITIAL_LR": 1e-3,
    "FINE_TUNE_LR": 1e-5,
    "DROPOUT_RATE": 0.4,
    "VALIDATION_SPLIT": 0.2,
    "TEST_SPLIT": 0.1,
    "SEED": 42,
    "CLASS_NAMES": ["Bacterial leaf blight", "Brown spot", "Leaf smut"],
    "NUM_CLASSES": 3,
    "EARLY_STOPPING_PATIENCE": 5,
    "REDUCE_LR_PATIENCE": 3,
    "FINE_TUNE_LAYERS": 30,
}
