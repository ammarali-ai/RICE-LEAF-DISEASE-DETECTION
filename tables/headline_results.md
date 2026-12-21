# Headline results (all from results/summary.json)

| Model | Random split acc | Scene split acc | Scene macro F1 | Scene 95% CI |
|---|---|---|---|---|
| Random Forest | 87.7 | 50.3 | 35.3 | 47.7 to 52.6 |
| SVM (RBF) | 92.3 | 46.9 | 38.6 | 44.3 to 49.4 |
| Custom CNN | 83.4 | 73.4 | 66.0 | 71.0 to 75.5 |
| EfficientNet-B0 (seed 42) | 96.6 | 82.0 | 77.5 | 80.0 to 83.8 |

## EfficientNet-B0 across seeds (scene split)

| Seed | Test acc | Macro F1 | Val acc | Best epoch | CPU minutes |
|---|---|---|---|---|---|
| 42 | 82.0 | 77.5 | 71.7 | 8 | 50.5 |
| 1 | 79.6 | 74.4 | 74.6 | 8 | 49.1 |
| 2 | 81.4 | 74.8 | 73.6 | 7 | 52.0 |

Seed summary keys: acc_mean, acc_std, f1_mean, f1_std

- acc_mean: 0.8101128472222223
- acc_std: 0.012306811526699496
- f1_mean: 0.7558936284175991
- f1_std: 0.01691235008666294

## Ablation: 256 px input (seed 42): test acc 79.9%, macro F1 74.3%

## Random split, near-duplicate vs clean test images

| Model | All | No near-copy (n=544) | Near-copy (n=1006) |
|---|---|---|---|
| svm | 92.3 | 82.5 | 97.6 |
| random_forest | 87.7 | 75.6 | 94.3 |
| cnn | 83.4 | 80.3 | 85.0 |
| effnet_b0 | 96.6 | 93.6 | 98.2 |
