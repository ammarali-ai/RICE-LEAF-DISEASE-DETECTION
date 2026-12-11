#!/bin/bash
# Reproduce every result in the reports with one command (Linux / macOS).
# CPU only. Training alone took about 6.4 hours on a 4-core machine; allow roughly 8-9 hours in total.
# Safe to re-run: finished steps are skipped and interrupted training resumes.
set -e
cd "$(dirname "$0")"
LOG=results/run_log.txt; mkdir -p results/random_split models/random_split
echo "=== run started $(date -u) ===" >> $LOG
python3 scripts/download_data.py --out raw                                      2>&1 | tee -a $LOG
[ -f data/splits.csv ] || python3 src/prepare_data.py --parquet_dir raw --out data 2>&1 | tee -a $LOG
python3 src/plot_samples.py; python3 src/plot_pipeline.py
# ---- Experiment 1: random split ----
R=results/random_split; M=models/random_split
[ -f $R/svm_metrics.json ] || python3 src/train_classical.py --data data --out $R              2>&1 | tee -a $LOG
[ -f $R/cnn_metrics.json ] || python3 src/train_dl.py --arch cnn --epochs 18 --lr 2e-3 --data data --out $R --models $M 2>&1 | tee -a $LOG
[ -f $R/effnet_b0_metrics.json ] || python3 src/train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --data data --out $R --models $M 2>&1 | tee -a $LOG
[ -f $R/duplicate_check.json ] || python3 src/duplicate_check.py --data data --out $R            2>&1 | tee -a $LOG
[ -f $R/clean_subset.json ] || python3 src/rescore_clean_subset.py                             2>&1 | tee -a $LOG
# ---- Experiment 2: scene split ----
[ -f data/scene_pairs.csv ] || python3 src/scene_graph.py                                       2>&1 | tee -a $LOG
[ -f data_group/splits.csv ] || python3 src/make_group_split.py --data data --out data_group     2>&1 | tee -a $LOG
./run_group_experiments.sh
G=results/group_split
[ -f $G/orb_audit_test_vs_train.json ] || python3 src/orb_audit.py --data data_group --out $G --query test --ref train --k 30 --min_inliers 25 2>&1 | tee -a $LOG
python3 src/group_bootstrap.py 2>&1 | tee -a $LOG
python3 src/compare.py 2>&1 | tee -a $LOG
python3 src/gradcam.py --ckpt models/group_split/effnet_b0_s42_best.pt --data data_group --out $G 2>&1 | tee -a $LOG
python3 -m pytest -q tests 2>&1 | tee -a $LOG
echo "=== run finished $(date -u) ===" >> $LOG
