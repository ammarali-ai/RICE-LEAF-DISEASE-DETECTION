"""Draw the pipeline overview figure (results/pipeline.png)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(12, 5.2)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis('off')


def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05', fc=fc, ec='#334e68', lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=9.5, wrap=True)


def arrow(x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color='#334e68', lw=1.3))


box(0.1, 2.1, 1.7, 1.0, 'Paddy Doctor\n10,407 field photos\n10 classes', '#e3f2fd')
box(2.2, 2.1, 1.7, 1.0, 'Clean\nremove 74 exact\nduplicates (MD5)\nresize 256x256', '#e3f2fd')
box(4.3, 3.4, 2.0, 1.1, 'Exp. 1: random split\nstratified 70/15/15\nseed 42', '#fff3e0')
box(4.3, 0.6, 2.0, 1.2, 'Exp. 2: scene split\npHash + ORB groups\nStratifiedGroupKFold\n70/15/15, seed 42', '#e8f5e9')
box(4.3, 2.15, 2.0, 0.9, 'Near-duplicate audit\npHash, embeddings, ORB', '#fce4ec')
box(6.8, 3.55, 2.3, 1.2, 'Hand-crafted features\nHSV + LBP + HOG\n-> Random Forest, SVM', '#ede7f6')
box(6.8, 1.95, 2.3, 1.2, 'Neural networks\nCustom CNN (scratch)\nEfficientNet-B0 (transfer)', '#ede7f6')
box(6.8, 0.35, 2.3, 1.2, 'Model selection on\nvalidation set only', '#ede7f6')
box(9.6, 1.4, 2.3, 2.6, 'Test set, used once:\naccuracy + 95% CI\nmacro P / R / F1\nconfusion matrix\nseed mean +/- std\nGrad-CAM', '#e0f7fa')
arrow(1.8, 2.6, 2.2, 2.6); arrow(3.9, 2.8, 4.3, 3.9); arrow(3.9, 2.4, 4.3, 1.2); arrow(3.9, 2.6, 4.3, 2.6)
arrow(5.3, 3.4, 5.3, 3.05); arrow(5.3, 2.15, 5.3, 1.8)
arrow(6.3, 3.95, 6.8, 4.1); arrow(6.3, 1.2, 6.8, 2.4); arrow(6.3, 3.95, 6.8, 2.6); arrow(6.3, 1.2, 6.8, 3.9)
arrow(7.95, 1.95, 7.95, 1.55); arrow(9.1, 4.1, 9.6, 3.4); arrow(9.1, 2.55, 9.6, 2.7); arrow(9.1, 0.95, 9.6, 2.0)
fig.tight_layout(); fig.savefig('results/pipeline.png', dpi=160)
