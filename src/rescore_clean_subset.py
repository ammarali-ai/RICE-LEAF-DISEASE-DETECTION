"""Random-split experiment only: re-score every model on the test images that have NO
near-duplicate in the training set (flags from duplicate_check.py). SVM and Random Forest
are re-fitted with the hyper-parameters already chosen on validation (deterministic);
the neural networks are loaded from their best-validation checkpoints."""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import SEED, load_split
from train_dl import DS, build, run_eval, MEAN, STD
import torchvision.transforms.v2 as T

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, R, M = (os.path.join(ROOT, p) for p in ['data', 'results/random_split', 'models/random_split'])
torch.set_num_threads(2)
F = {s: np.load(f'{D}/handcrafted_{s}.npy') for s in ['train', 'test']}
_, ytr = load_split(D, 'train'); xte, yte = load_split(D, 'test')
flags = pd.read_csv(f'{R}/test_flags.csv'); assert (flags.label.values == yte).all()
clean = ~flags.near_dup.values
preds = {}
svm = json.load(open(f'{R}/svm_metrics.json')); rf = json.load(open(f'{R}/random_forest_metrics.json'))
preds['svm'] = make_pipeline(StandardScaler(), SVC(C=svm['best_C'], kernel='rbf', gamma='scale')).fit(F['train'], ytr).predict(F['test'])
mf = rf['best_max_features']; mf = float(mf) if mf[0].isdigit() else mf
preds['random_forest'] = RandomForestClassifier(n_estimators=500, max_features=mf, n_jobs=2, random_state=SEED).fit(F['train'], ytr).predict(F['test'])
for k in ['cnn', 'effnet_b0']:
    ck = torch.load(f'{M}/{k}_best.pt', weights_only=False); m, S = build(ck['arch']); m.load_state_dict(ck['state'])
    tf = T.Compose([T.Resize(S, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    preds[k], _ = run_eval(m, torch.utils.data.DataLoader(DS(xte, yte, tf), 64))
out = {}
for k, p in preds.items():
    stored = json.load(open(f'{R}/{k}_metrics.json'))['accuracy']
    out[k] = dict(acc_all=float((p == yte).mean()), acc_all_reported=stored,
                  acc_no_near_duplicate=float((p[clean] == yte[clean]).mean()),
                  acc_near_duplicate=float((p[~clean] == yte[~clean]).mean()))
    np.save(f'{R}/{k}_test_pred.npy', p)
res = dict(n_test=int(len(yte)), n_no_near_duplicate=int(clean.sum()), n_near_duplicate=int((~clean).sum()), models=out)
json.dump(res, open(f'{R}/clean_subset.json', 'w'), indent=2); print(json.dumps(res, indent=2))
