"""Automatic checks of data integrity, split correctness and metric code.
Run from the repository root:  python -m pytest -q tests"""
import json, os, sys
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from common import CLASSES, evaluate  # noqa: E402

RANDOM = os.path.join(ROOT, 'data', 'splits.csv')
GROUP = os.path.join(ROOT, 'data_group', 'splits.csv')
need = pytest.mark.skipif(not (os.path.exists(RANDOM) and os.path.exists(GROUP)), reason='run data preparation first')


@need
def test_same_images_in_both_protocols():
    a, b = pd.read_csv(RANDOM), pd.read_csv(GROUP)
    assert len(a) == len(b) == 10333
    assert (a.path.values == b.path.values).all()


@need
def test_no_exact_duplicates():
    a = pd.read_csv(RANDOM)
    assert a.md5.is_unique


@need
@pytest.mark.parametrize('path', [RANDOM, GROUP])
def test_splits_disjoint_and_complete(path):
    d = pd.read_csv(path)
    assert set(d.split) == {'train', 'val', 'test'}
    assert d.path.is_unique
    for c in CLASSES:  # every class present in every split
        assert set(d[d.label == c].split) == {'train', 'val', 'test'}


@need
def test_labels_valid():
    d = pd.read_csv(GROUP)
    assert set(d.label) == set(CLASSES)
    assert (d.label_id == d.label.map(CLASSES.index)).all()


@need
def test_no_scene_group_crosses_splits():
    d = pd.read_csv(GROUP)
    assert (d.groupby('group').split.nunique() == 1).all()


@need
def test_split_proportions():
    for path in [RANDOM, GROUP]:
        share = pd.read_csv(path).split.value_counts(normalize=True)
        assert 0.67 < share['train'] < 0.73 and 0.13 < share['test'] < 0.17


def test_evaluate_metrics(tmp_path):
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9])
    p = y.copy(); p[0] = 1; p[5] = 3  # two mistakes out of 20
    r = evaluate(y, p, 'toy', str(tmp_path), n_boot=200)
    assert r['accuracy'] == pytest.approx(0.9)
    assert r['accuracy_ci95'][0] <= 0.9 <= r['accuracy_ci95'][1]
    assert np.array(r['confusion_matrix']).sum() == 20
    assert os.path.exists(tmp_path / 'toy_metrics.json')


def test_saved_results_consistent():
    """Accuracy stored in every metrics file equals the accuracy recomputed from its confusion matrix."""
    found = 0
    for sub in ['random_split', 'group_split']:
        d = os.path.join(ROOT, 'results', sub)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if f.endswith('_metrics.json'):
                m = json.load(open(os.path.join(d, f))); cm = np.array(m['confusion_matrix'])
                assert m['accuracy'] == pytest.approx(np.trace(cm) / cm.sum())
                assert m['n_test'] == cm.sum()
                found += 1
    if found == 0:
        pytest.skip('no results yet')
