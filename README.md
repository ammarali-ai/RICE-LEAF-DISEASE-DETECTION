# Rice Leaf Disease Detection from Field Photographs

**A leakage-aware comparison of Random Forest, SVM, a custom CNN and EfficientNet-B0 transfer learning on 10,333 rice field photos.**

Author: **Muhammad Ammar Ali** (BS Artificial Intelligence, The Islamia University of Bahawalpur, 2020–2024)
Rebuilt and re-evaluated: **December 2026**, based on the author's July 2024 final year project. Prepared with AI assistance; see [Use of AI tools](#use-of-ai-tools).

## Summary

This project classifies smartphone photographs of rice plants into ten classes: seven diseases (bacterial leaf blight, bacterial leaf streak, bacterial panicle blight, blast, brown spot, downy mildew, tungro), two kinds of pest damage (dead heart, hispa) and healthy plants. It compares four approaches under identical conditions on the public Paddy Doctor dataset. The key finding is that a conventional random train/test split is **heavily inflated by near-duplicate photos**: 64.9% of random-split test images have a near-copy in training. On a **leak-free scene split**, where all photos of the same scene stay on one side, transfer learning with EfficientNet-B0 is the best model at **81.0% ± 1.2 points** test accuracy (3 seeds), while classical models fall to about 50%.

## Results

All numbers below are read from [`results/summary.json`](results/summary.json), which is produced by running the code. Accuracy is on the held-out test set, used once per model; percentages are rounded to 1 decimal place.

| Model | Exp. 1: random split (n = 1,550) | Exp. 2: scene split, main result (n = 1,536) | Exp. 2 macro F1 |
|---|---|---|---|
| Random Forest (HSV + LBP + HOG features) | 87.7% | 50.3% | 35.3% |
| SVM, RBF kernel (same features) | 92.3% | 46.9% | 38.6% |
| Custom CNN, trained from scratch | 83.4% | 73.4% | 66.0% |
| **EfficientNet-B0, transfer learning** | **96.6%** | **82.0%** (seed 42); **81.0% ± 1.2** over seeds 42, 1, 2 | 77.5% |

- **Experiment 1** uses a stratified random 70/15/15 split (seed 42), as in most published work. It is reported for comparison only.
- **Experiment 2** (the honest estimate) groups photos of the same scene using perceptual hashing and ORB keypoint matching, then splits whole groups 70/15/15 with `StratifiedGroupKFold` (seed 42). No group crosses splits.
- The demo model `models/group_split/effnet_b0_s42_best.pt` is the seed-42 model, so its test accuracy (82.0%) is not the same as the 3-seed mean (81.0%).

![Comparison](results/comparison.png)

### Comparison with the CV claim

The author's CV describes the 2024 project as reaching "92% accuracy across a 10,000+ image dataset". The original code and results are not available, so that number cannot be confirmed. This rebuild uses 10,333 images and the same four model families. **Transfer learning is again the best model**, but the honest leak-free accuracy is **81.0%**; the random-split figure (96.6%) is inflated by near-duplicates and should not be quoted as real-world accuracy.

## How to run

### On Windows (step by step)

1. Install **Python 3.12 or newer** (tested with Python 3.13) from <https://www.python.org/downloads/> and tick **"Add Python to PATH"** during installation.
2. Download this repository (green **Code** button, then **Download ZIP**) and unzip it, or `git clone` it.
3. Open the folder, click the address bar, type `cmd` and press Enter. A Command Prompt opens in the folder.
4. Run:
   ```bat
   run_all.bat
   ```
   This installs the packages, downloads the dataset (about 816 MB, checked with SHA-256), and runs every experiment. Neural-network training alone took about 6.4 hours on the 4-core cloud machine used here (no GPU); allow roughly 8–9 hours for the whole pipeline, and longer on a slower laptop. If it stops, run it again: finished steps are skipped and training resumes.
5. To diagnose your own photo after training:
   ```bat
   python src\predict.py --ckpt models\group_split\effnet_b0_s42_best.pt C:\path\to\photo.jpg
   ```

> Note: all results were produced on Linux. `run_all.bat` runs the same steps as `run_all.sh`, but it has not yet been tested on a Windows computer; please report any problem.

### On Linux or macOS

```bash
pip install -r requirements.txt
./run_all.sh                       # full pipeline, CPU only
python -m pytest -q tests          # automatic tests
python src/predict.py --ckpt models/group_split/effnet_b0_s42_best.pt photo.jpg
```

## Project structure

```text
scripts/download_data.py     download the dataset and verify SHA-256 checksums
src/prepare_data.py          remove exact duplicates, resize to 256x256, random split (Exp. 1)
src/duplicate_check.py       near-duplicate audit of the random split (pHash + embeddings)
src/rescore_clean_subset.py  re-score Exp. 1 models on test images without near-copies
src/scene_graph.py           ORB + RANSAC matching between visually similar images
src/make_group_split.py      scene groups and the leak-free split (Exp. 2)
src/orb_audit.py             residual leakage check of the final split
src/train_classical.py       HSV + LBP + HOG features, Random Forest and SVM
src/train_dl.py              custom CNN and EfficientNet-B0 (resumable training)
src/common.py                data loading, metrics, bootstrap CI, confusion matrix
src/compare.py               results/summary.json, tables and figures
src/gradcam.py               Grad-CAM heat maps
src/predict.py               diagnose new photos
tests/                       automatic tests (split integrity, no leakage, metrics)
run_all.sh / run_all.bat     one command to reproduce everything
results/                     metrics, confusion matrices, logs, figures
```

Model weights (`models/`) and images (`data/`) are not stored in the repository; `run_all` recreates them.

## Dataset and licence

- **Data:** Paddy Doctor competition training set, 10 classes, 10,407 images (10,333 after removing 74 exact duplicates), field photos from Tamil Nadu, India. Paper: Petchiammal A *et al.*, "Paddy Doctor: A visual image dataset for automated paddy disease classification and benchmarking," CODS-COMAD 2023, [doi:10.1145/3570991.3570994](https://doi.org/10.1145/3570991.3570994).
- **Copy used:** public Hugging Face mirror [`PawanKapakayala/paddy-disease-classification`](https://huggingface.co/datasets/PawanKapakayala/paddy-disease-classification), downloaded 10 Dec 2026.
- **Licence:** the mirror does not state a licence; the authors describe the data as openly released for research, and the IEEE DataPort record of the parent dataset ([doi:10.21227/hz4v-af08](https://doi.org/10.21227/hz4v-af08)) lists Creative Commons Attribution (CC BY 4.0; checked 21 Dec 2026). Please credit the dataset authors. It is used here for **non-commercial research and education only**, and images are not redistributed in this repository. Confirm the terms with the dataset authors before any commercial use of the data or of models trained on it.
- **Code licence:** MIT (see `LICENSE`).

## How to cite

```text
M. A. Ali, "Rice Leaf Disease Detection from Field Photographs: A Leakage-Aware Comparison of
Random Forest, SVM, a Custom CNN and Transfer Learning with EfficientNet-B0," project report,
rebuilt December 2026 (based on a BS AI final year project, The Islamia University of Bahawalpur, 2024).
```

Please also cite the Paddy Doctor paper above if you use the data.

## Use of AI tools

This project was rebuilt in December 2026 with substantial help from an AI assistant (Claude, by Anthropic), working under the author's direction.

- **The AI assistant** selected and downloaded the dataset, wrote the code, ran all experiments on a cloud CPU machine, designed the near-duplicate audit, produced all figures and tables from the saved results, and drafted the README and reports.
- **The author** defined the project (based on the author's 2024 final year project), directed the work and the honesty rules, and is responsible for reviewing and defending it.
- **Not yet done:** the author has not yet re-run the code on the author's own computer. Until that is done, nothing here should claim that the author personally reproduced the results.
- **Re-run check (21 Dec 2026):** on a fresh machine the data download (SHA-256 checked), data preparation, random split, Random Forest and SVM were re-run by the AI assistant and matched the reported results exactly (identical confusion matrices). The scene grouping and the neural networks were not re-run.
- No result was typed by hand or tuned to match the CV figure; every number comes from files written by the code.

This is portfolio and research-preparation work, not the original 2024 submission, and should not be submitted to a university or examiner as unaided work.

## Documents and earlier version

A one-page summary is in [`docs/Rice_Leaf_Disease_Detection_One_Page_Summary.pdf`](docs/Rice_Leaf_Disease_Detection_One_Page_Summary.pdf). Per-class results for every model, the seed and ablation tables, and all confusion matrices (as CSV) are in [`tables/`](tables/); every figure is in [`results/`](results/).

The project report, the thesis and the final submission report are in [`docs/`](docs/): [Project Report](docs/Rice_Leaf_Disease_Detection_Project_Report.pdf), [Thesis](docs/Rice_Leaf_Disease_Detection_Thesis.pdf) and [Final Submission Report](docs/Rice_Leaf_Disease_Detection_Final_Submission_Report.pdf). The declaration pages carry the author's typed signature (21 December 2026) and the honest AI-use statement. The repository's first version (a 2026 full-stack web app with a MobileNetV2 model) is kept unchanged on the branch [`v1-original`](../../tree/v1-original).

## Licence

Code: MIT licence. Dataset: see [Dataset and licence](#dataset-and-licence).
