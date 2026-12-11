"""Figure: random-split test images next to their most similar training image (pHash)."""
import os
import imagehash
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, 'data', 'splits.csv'))
H = np.array([np.packbits(imagehash.phash(Image.open(os.path.join(ROOT, 'data', p))).hash.flatten()) for p in df.path])
te, tr = np.where(df.split == 'test')[0], np.where(df.split == 'train')[0]
d = np.unpackbits(H[te][:, None, :] ^ H[tr][None, :, :], axis=2).sum(2)
nn_d, nn_i = d.min(1), tr[d.argmin(1)]
rng = np.random.default_rng(7)
fig, axes = plt.subplots(3, 6, figsize=(14, 7.6))
for r, target in enumerate([2, 6, 10]):
    cand = np.where(nn_d == target)[0]
    for k, c in enumerate(rng.choice(cand, 3, replace=False)):
        for j, (idx, who) in enumerate([(te[c], 'test'), (nn_i[c], 'train')]):
            ax = axes[r, 2 * k + j]; ax.imshow(Image.open(os.path.join(ROOT, 'data', df.path[idx]))); ax.axis('off')
            ax.set_title(f"{who}: {df.label[idx].replace('_', ' ')}" + (f'\nd = {target}' if who == 'test' else '\n'), fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, 'results', 'pairs_examples.png'), dpi=110)
print('saved')
