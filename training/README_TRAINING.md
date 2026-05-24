# Training Guide

## 1. Install dependencies
```bash
pip install -r requirements.txt
```

## 2. Download the Kaggle dataset
```bash
kaggle datasets download -d vbookshelf/rice-leaf-diseases -p data --unzip
```
This creates `data/` with three folders:
- `Bacterial leaf blight/`
- `Brown spot/`
- `Leaf smut/`

## 3. Train the model
```bash
python train.py --data-dir data --epochs 20 --output ../backend/model.h5
```

## 4. Output files
After training, two files are written to `backend/`:
- `model.h5` — the trained MobileNetV2 model
- `class_names.json` — ordered list of class labels

## Alternative: Google Colab (recommended for GPU)
Upload `train.py` to Colab, mount your Drive, run training, download `model.h5`.
