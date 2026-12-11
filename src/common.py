"""Shared helpers: class names, image cache loading, and evaluation metrics."""
import json, os
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ['bacterial_leaf_blight', 'bacterial_leaf_streak', 'bacterial_panicle_blight',
           'blast', 'brown_spot', 'dead_heart', 'downy_mildew', 'hispa', 'normal', 'tungro']
SEED = 42


def load_split(data_dir, split):
    """Return (images uint8 [N,256,256,3], labels int[N]) for a split, cached as .npy."""
    cache = os.path.join(data_dir, f'cache_{split}.npz')
    if os.path.exists(cache):
        z = np.load(cache)
        return z['x'], z['y']
    df = pd.read_csv(os.path.join(data_dir, 'splits.csv'))
    df = df[df.split == split].reset_index(drop=True)
    x = np.stack([np.asarray(Image.open(os.path.join(data_dir, p)).convert('RGB')) for p in df.path])
    y = df.label_id.values.astype(np.int64)
    np.savez(cache, x=x, y=y)
    return x, y


def evaluate(y_true, y_pred, name, out_dir, extra=None, n_boot=1000):
    """Compute test metrics, a 95% bootstrap CI for accuracy, and save a confusion matrix plot."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                                 f1_score, precision_score, recall_score)
    os.makedirs(out_dir, exist_ok=True)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(SEED)
    correct = (y_true == y_pred).astype(float)
    boots = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(n_boot)]
    res = dict(model=name, n_test=int(len(y_true)),
               accuracy=float(accuracy_score(y_true, y_pred)),
               accuracy_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
               macro_precision=float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
               macro_recall=float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
               macro_f1=float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
               per_class=classification_report(y_true, y_pred, labels=list(range(len(CLASSES))),
                                               target_names=CLASSES, output_dict=True, zero_division=0))
    if extra:
        res.update(extra)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
    res['confusion_matrix'] = cm.tolist()
    json.dump(res, open(os.path.join(out_dir, f'{name}_metrics.json'), 'w'), indent=2)
    np.save(os.path.join(out_dir, f'{name}_test_pred.npy'), y_pred)
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha='center', va='center', fontsize=8,
                    color='white' if cmn[i, j] > 0.5 else 'black')
    short = [c.replace('bacterial_', 'bact_').replace('_', ' ') for c in CLASSES]
    ax.set_xticks(range(len(CLASSES)), short, rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(CLASSES)), short, fontsize=8)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(f'{name}: test accuracy {res["accuracy"]*100:.2f}%')
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, f'{name}_confusion.png'), dpi=150); plt.close(fig)
    print(f'{name}: acc={res["accuracy"]:.4f} CI95={res["accuracy_ci95"]} macroF1={res["macro_f1"]:.4f}')
    return res
