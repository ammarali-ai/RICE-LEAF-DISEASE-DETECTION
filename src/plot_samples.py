"""Save one random training image per class as a figure."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from common import CLASSES, load_split

x, y = load_split('data', 'train')
rng = np.random.default_rng(1)
fig, axes = plt.subplots(2, 5, figsize=(13, 6))
for c, ax in enumerate(axes.ravel()):
    ax.imshow(x[rng.choice(np.where(y == c)[0])]); ax.set_title(CLASSES[c].replace('_', ' '), fontsize=10); ax.axis('off')
fig.tight_layout(); fig.savefig('results/sample_images.png', dpi=110)
