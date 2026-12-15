# CLAUDE.md

Notes for Claude Code (or any AI coding assistant) working in this repository.

## What this project is

Ten-class rice disease classification from smartphone field photos (Paddy Doctor data, 10,333
images after removing exact duplicates). It compares Random Forest and SVM on hand-crafted
features, a CNN trained from scratch, and EfficientNet-B0 transfer learning under two protocols:

1. **Random split** (Experiment 1): reported only to show how much near-duplicate photos inflate
   accuracy.
2. **Scene split** (Experiment 2, the main result): photos of the same scene are grouped with
   perceptual hashing and ORB keypoint matching, and whole groups go to train, validation or test.

Author: Muhammad Ammar Ali. Rebuilt in December 2026 from his 2024 final-year project, with AI
assistance (see the README).

## Ground rules

- **Every number must come from `results/`** (mainly `results/summary.json`, written by
  `src/compare.py`). Never type a result by hand.
- **The scene split is the honest number.** Never present a random-split accuracy (for example
  96.6%) as real-world accuracy. 64.9% of random-split test photos have a near-copy in training.
- **No scene group may cross splits.** `tests/test_pipeline.py::test_no_scene_group_crosses_splits`
  must pass after any change to the split code.
- **Choose models on validation only.** The test set is scored once per model.
- Report the 3-seed mean (81.0% ± 1.2) as the headline. The demo checkpoint is seed 42 (82.0%).
- **Do not bring back the old "92% accuracy" CV figure.** It could not be confirmed.
- The dataset mirror states no licence. Do not commit images or trained weights to this public repo
  until the licence is confirmed.
- Keep the "Use of AI tools" section and the academic-integrity line. Polishing must never soften
  limitations.

## Layout

| Path | What it holds |
|---|---|
| `scripts/download_data.py` | Downloads the Paddy Doctor parquet files |
| `src/prepare_data.py` | Decoding, duplicate removal, random split |
| `src/scene_graph.py`, `src/make_group_split.py` | Scene grouping and the leak-free split |
| `src/train_classical.py` | HSV + LBP + HOG features with Random Forest and SVM |
| `src/train_dl.py` | Scratch CNN and EfficientNet-B0 (`--arch cnn|effnet_b0`) |
| `src/duplicate_check.py`, `src/leakage_check.py`, `src/orb_audit.py` | Leakage audits |
| `src/group_bootstrap.py` | Group bootstrap confidence intervals |
| `src/compare.py` | Builds `results/summary.json`, `comparison.md` and the figures |
| `src/predict.py` | Classify your own photos with a saved checkpoint |
| `tests/test_pipeline.py` | Split, duplicate and results-consistency tests |

## Common commands

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
./run_all.sh                       # full pipeline; skips steps whose outputs already exist
python -m pytest -q tests
python src/predict.py --ckpt models/group_split/effnet_b0_s42_best.pt photo.jpg
```

## Practical limits

- Training runs on CPU but is slow (hours for the deep models). Scripts skip finished steps, so an
  interrupted run can be restarted with the same command.
- Large and regenerable files (`raw/`, `data/images/`, feature caches, checkpoints) are git-ignored.
