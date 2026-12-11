@echo off
REM Reproduce every result on Windows (CPU only). Run from the repository folder:
REM   run_all.bat
REM Needs Python 3.12 or newer on PATH (tested with 3.13). Training alone took about 6.4 hours on a 4-core machine; allow roughly 8-9 hours in total.
REM Safe to re-run: finished steps are skipped and interrupted training resumes.
setlocal
cd /d "%~dp0"
if not exist results\random_split mkdir results\random_split
if not exist models\random_split mkdir models\random_split
python -m pip install -r requirements.txt || goto :error
python scripts\download_data.py --out raw || goto :error
if not exist data\splits.csv python src\prepare_data.py --parquet_dir raw --out data || goto :error
python src\plot_samples.py
python src\plot_pipeline.py
set R=results\random_split
set M=models\random_split
if not exist %R%\svm_metrics.json python src\train_classical.py --data data --out %R% || goto :error
if not exist %R%\cnn_metrics.json python src\train_dl.py --arch cnn --epochs 18 --lr 2e-3 --data data --out %R% --models %M% || goto :error
if not exist %R%\effnet_b0_metrics.json python src\train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --data data --out %R% --models %M% || goto :error
if not exist %R%\duplicate_check.json python src\duplicate_check.py --data data --out %R% || goto :error
if not exist %R%\clean_subset.json python src\rescore_clean_subset.py || goto :error
if not exist data\scene_pairs.csv python src\scene_graph.py || goto :error
if not exist data_group\splits.csv python src\make_group_split.py --data data --out data_group || goto :error
set G=results\group_split
set GM=models\group_split
if not exist %G% mkdir %G%
if not exist %GM% mkdir %GM%
if not exist %G%\svm_metrics.json python src\train_classical.py --data data_group --out %G% || goto :error
for %%S in (42 1 2) do (
  if not exist %G%\effnet_b0_s%%S_metrics.json python src\train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --seed %%S --tag effnet_b0_s%%S --data data_group --out %G% --models %GM% || goto :error
)
if not exist %G%\cnn_s42_metrics.json python src\train_dl.py --arch cnn --epochs 18 --lr 2e-3 --seed 42 --tag cnn_s42 --data data_group --out %G% --models %GM% || goto :error
if not exist %G%\effnet_b0_256_s42_metrics.json python src\train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --seed 42 --size 256 --tag effnet_b0_256_s42 --data data_group --out %G% --models %GM% || goto :error
if not exist %G%\orb_audit_test_vs_train.json python src\orb_audit.py --data data_group --out %G% --query test --ref train --k 30 --min_inliers 25 || goto :error
python src\group_bootstrap.py || goto :error
python src\compare.py || goto :error
python src\gradcam.py --ckpt models\group_split\effnet_b0_s42_best.pt --data data_group --out %G% || goto :error
python -m pytest -q tests || goto :error
echo All steps finished.
exit /b 0
:error
echo A step failed. Fix the error above and run run_all.bat again; finished steps are skipped.
exit /b 1
