"""Collect all saved results into results/summary.json and results/comparison.md, and draw
the comparison figures. Every number in the reports and README is read from summary.json."""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results')
NAMES = {'random_forest': 'Random Forest', 'svm': 'SVM (RBF)', 'cnn': 'Custom CNN (scratch)',
         'effnet_b0': 'EfficientNet-B0 (transfer)'}


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def brief(m):
    return dict(accuracy=m['accuracy'], ci95=m['accuracy_ci95'], macro_precision=m['macro_precision'],
                macro_recall=m['macro_recall'], macro_f1=m['macro_f1'], n_test=m['n_test'],
                val_accuracy=m.get('val_accuracy'), tta_used=m.get('tta_used'), best_epoch=m.get('best_epoch'),
                train_minutes_cpu=m.get('train_minutes_cpu'), params=m.get('params'))


S = dict(random_split={}, group_split={})
rs = os.path.join(R, 'random_split')
for k in NAMES:
    m = load(os.path.join(rs, f'{k}_metrics.json'))
    if m:
        S['random_split'][k] = brief(m)
gs = os.path.join(R, 'group_split')
for k, f in [('random_forest', 'random_forest'), ('svm', 'svm'), ('cnn', 'cnn_s42'), ('effnet_b0', 'effnet_b0_s42'),
             ('effnet_b0_256', 'effnet_b0_256_s42')]:
    m = load(os.path.join(gs, f'{f}_metrics.json'))
    if m:
        S['group_split'][k] = brief(m)
seeds = {}
for s in [42, 1, 2]:
    m = load(os.path.join(gs, f'effnet_b0_s{s}_metrics.json'))
    if m:
        seeds[s] = brief(m)
if seeds:
    acc = np.array([v['accuracy'] for v in seeds.values()]); f1 = np.array([v['macro_f1'] for v in seeds.values()])
    S['group_split']['effnet_b0_seeds'] = dict(seeds=list(seeds), per_seed=seeds, acc_mean=float(acc.mean()),
                                               acc_std=float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
                                               f1_mean=float(f1.mean()), f1_std=float(f1.std(ddof=1)) if len(f1) > 1 else 0.0)
S['random_split']['clean_subset'] = load(os.path.join(rs, 'clean_subset.json'))
S['random_split']['duplicate_check'] = load(os.path.join(rs, 'duplicate_check.json'))
S['group_split']['orb_audit'] = load(os.path.join(gs, 'orb_audit_test_vs_train.json'))
S['group_split']['group_bootstrap'] = load(os.path.join(gs, 'group_bootstrap.json'))
S['dataset_random'] = load(os.path.join(ROOT, 'data', 'dataset_summary.json'))
S['dataset_group'] = load(os.path.join(ROOT, 'data_group', 'dataset_summary.json'))
json.dump(S, open(os.path.join(R, 'summary.json'), 'w'), indent=2)

# ---- markdown table ----
lines = ['| Model | Exp. 1 random split: accuracy | Exp. 1 macro F1 | Exp. 2 scene split: accuracy | Exp. 2 macro F1 |',
         '|---|---|---|---|---|']
for k, n in NAMES.items():
    a, b = S['random_split'].get(k), S['group_split'].get(k)
    f = lambda d, key: f"{d[key]*100:.2f}%" if d else 'n/a'
    lines.append(f"| {n} | {f(a,'accuracy')} | {f(a,'macro_f1')} | {f(b,'accuracy')} | {f(b,'macro_f1')} |")
open(os.path.join(R, 'comparison.md'), 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))

# ---- figure: both experiments ----
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(NAMES)); w = 0.38
for i, (exp, lab, col) in enumerate([('random_split', 'Exp. 1: random split', '#9fb3c8'), ('group_split', 'Exp. 2: scene split', '#1f5f8b')]):
    vals = [S[exp].get(k) for k in NAMES]
    acc = [v['accuracy'] * 100 if v else 0 for v in vals]
    err = [[(v['accuracy'] - v['ci95'][0]) * 100 if v else 0 for v in vals], [(v['ci95'][1] - v['accuracy']) * 100 if v else 0 for v in vals]]
    ax.bar(x + (i - 0.5) * w, acc, w, yerr=err, capsize=3, color=col, label=lab)
    for xi, a in zip(x, acc):
        if a:
            ax.text(xi + (i - 0.5) * w, a + 2.2, f'{a:.1f}', ha='center', fontsize=8.5)
ax.axhline(10, color='grey', ls=':', lw=1); ax.text(3.55, 11, 'chance (10 classes)', fontsize=7.5, color='grey', ha='right')
ax.set_xticks(x, list(NAMES.values()), fontsize=9); ax.set_ylim(0, 118); ax.set_ylabel('Test accuracy (%)')
ax.legend(loc='upper center', ncol=2, fontsize=9); ax.set_title('Test accuracy with 95% bootstrap interval')
fig.tight_layout(); fig.savefig(os.path.join(R, 'comparison.png'), dpi=160); plt.close(fig)

# ---- training curves ----
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for exp, ls in [('random_split', '--'), ('group_split', '-')]:
    for f, lab, col in [('cnn' if exp == 'random_split' else 'cnn_s42', 'CNN', '#d9822b'),
                        ('effnet_b0' if exp == 'random_split' else 'effnet_b0_s42', 'EffNet-B0', '#1f5f8b')]:
        h = load(os.path.join(R, exp, f'{f}_history.json'))
        if h:
            e = [q['epoch'] for q in h]; tag = 'Exp.1' if exp == 'random_split' else 'Exp.2'
            axs[0].plot(e, [q['train_acc'] * 100 for q in h], ls, color=col, label=f'{lab} {tag}')
            axs[1].plot(e, [q['val_acc'] * 100 for q in h], ls, color=col, label=f'{lab} {tag}')
for a_, t in zip(axs, ['Training accuracy (%)', 'Validation accuracy (%)']):
    a_.set_title(t); a_.set_xlabel('Epoch'); a_.legend(fontsize=8); a_.set_ylim(20, 100); a_.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(R, 'training_curves.png'), dpi=160); plt.close(fig)

# ---- per-class F1 of best model in both experiments ----
from common import CLASSES
m1 = load(os.path.join(rs, 'effnet_b0_metrics.json')); m2 = load(os.path.join(gs, 'effnet_b0_s42_metrics.json'))
if m1 and m2:
    fig, ax = plt.subplots(figsize=(10, 3.8)); x = np.arange(len(CLASSES))
    ax.bar(x - 0.2, [m1['per_class'][c]['f1-score'] * 100 for c in CLASSES], 0.4, color='#9fb3c8', label='Exp. 1: random split')
    ax.bar(x + 0.2, [m2['per_class'][c]['f1-score'] * 100 for c in CLASSES], 0.4, color='#1f5f8b', label='Exp. 2: scene split')
    ax.set_xticks(x, [c.replace('bacterial_', 'bact. ').replace('_', ' ') for c in CLASSES], rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('F1-score (%)'); ax.set_ylim(0, 118); ax.legend(loc='upper center', ncol=2, fontsize=9); ax.set_title('EfficientNet-B0 per-class F1 on the test set (seed 42)')
    fig.tight_layout(); fig.savefig(os.path.join(R, 'perclass_f1.png'), dpi=160); plt.close(fig)
print('summary written')
