#!/bin/bash
# Main experiments on the group-aware split. Safe to re-run: finished steps are skipped
# and interrupted neural-network runs resume from their last epoch.
cd "$(dirname "$0")"
D=data_group; R=results/group_split; M=models/group_split
mkdir -p $R $M
[ -f $R/svm_metrics.json ] || python3 src/train_classical.py --data $D --out $R >> $R/classical_train.log 2>&1
for S in 42 1 2; do
  [ -f $R/effnet_b0_s${S}_metrics.json ] || python3 src/train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --seed $S --tag effnet_b0_s${S} --data $D --out $R --models $M >> $R/effnet_b0_s${S}_train.log 2>&1
  if [ $S = 42 ]; then
    [ -f $R/cnn_s42_metrics.json ] || python3 src/train_dl.py --arch cnn --epochs 18 --lr 2e-3 --seed 42 --tag cnn_s42 --data $D --out $R --models $M >> $R/cnn_s42_train.log 2>&1
  fi
done
[ -f $R/effnet_b0_256_s42_metrics.json ] || python3 src/train_dl.py --arch effnet_b0 --epochs 8 --lr 1e-3 --seed 42 --size 256 --tag effnet_b0_256_s42 --data $D --out $R --models $M >> $R/effnet_b0_256_s42_train.log 2>&1
echo ALL_DONE >> $R/run.log
