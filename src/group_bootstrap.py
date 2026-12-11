"""Scene-group bootstrap for the scene-split test set. Photos from the same scene are not
independent, so the ordinary image-level bootstrap understates uncertainty. Here we
resample whole scene groups (1,000 times, seed 42) and report a 95% interval for accuracy."""
import json, os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, 'results', 'group_split')
df = pd.read_csv(os.path.join(ROOT, 'data_group', 'splits.csv'))
te = df[df.split == 'test'].reset_index(drop=True)
y = te.label_id.values; groups = te.group.values
ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
rng = np.random.default_rng(42)
samples = [np.concatenate([idx[g] for g in rng.choice(ug, len(ug), replace=True)]) for _ in range(1000)]
out = dict(n_test=int(len(y)), n_test_groups=int(len(ug)), models={})
for f in sorted(os.listdir(G)):
    if f.endswith('_test_pred.npy'):
        k = f[:-len('_test_pred.npy')]; p = np.load(os.path.join(G, f)); c = (p == y).astype(float)
        accs = [c[s].mean() for s in samples]
        out['models'][k] = dict(accuracy=float(c.mean()), group_ci95=[float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))])
json.dump(out, open(os.path.join(G, 'group_bootstrap.json'), 'w'), indent=2)
print(json.dumps(out, indent=2))
