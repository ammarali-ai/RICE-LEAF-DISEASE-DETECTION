"""Group-aware split. The Paddy Doctor photos were taken in bursts, so many images are
near-copies of each other. A random split puts near-copies in both training and test,
which inflates test scores. Here we:
  1. compute a 64-bit perceptual hash (pHash) of every image,
  2. link two images of the SAME class if their pHash Hamming distance is <= 12 of 64 bits
     (visual inspection: pairs up to 12 were almost always burst shots of the same scene),
  3. ALSO link two images of the same class if ORB keypoint matching finds >= 20 RANSAC
     inliers between them (pairs from scene_graph.py; random pairs give a median of 1 and a
     99th percentile of 8 inliers). pHash alone missed many re-shot / shifted photos: on the
     first, pHash-only split, 47% of test photos still had a same-scene photo in training.
     Only same-class links are used because (a) a near-copy with a different label cannot
     inflate the score, and (b) cross-class links chained unrelated scenes into one huge group,
  4. take connected components as "scene groups",
  5. split whole groups 70/15/15 with StratifiedGroupKFold (20 folds: 14 train, 3 val,
     3 test), stratified by class, seed 42.
Output: <out>/splits.csv (same images as data/, new split column + group id)."""
import argparse, json, os
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='data_group')
    ap.add_argument('--thresh', type=int, default=12)
    ap.add_argument('--min_inliers', type=int, default=20)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.data, 'splits.csv')).rename(columns={'split': 'random_split'})
    H = np.array([np.packbits(imagehash.phash(Image.open(os.path.join(a.data, p))).hash.flatten()) for p in df.path])
    N = len(H); rows, cols = [], []
    for i in range(0, N, 500):
        d = np.unpackbits(H[i:i + 500, None, :] ^ H[None, :, :], axis=2).sum(2)
        r, c = np.where(d <= a.thresh); rows.append(r + i); cols.append(c)
    P = pd.read_csv(os.path.join(a.data, 'scene_pairs.csv'))
    P = P[P.inliers >= a.min_inliers]
    rows.append(P.i.values); cols.append(P.j.values)
    r, c = np.concatenate(rows), np.concatenate(cols)
    L = df.label_id.values
    keep = L[r] == L[c]
    rows, cols = [r[keep]], [c[keep]]
    A = csr_matrix((np.ones(sum(map(len, rows)), dtype=np.int8), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))
    n_groups, group = connected_components(A, directed=False)
    df['group'] = group
    df['phash'] = [h.tobytes().hex() for h in H]
    fold = np.zeros(N, dtype=int)
    for k, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED).split(df, df.label, df.group)):
        fold[idx] = k
    df['split'] = np.where(fold < 14, 'train', np.where(fold < 17, 'val', 'test'))
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(os.path.join(a.out, 'images')):
        os.symlink(os.path.abspath(os.path.join(a.data, 'images')), os.path.join(a.out, 'images'))
    df.to_csv(os.path.join(a.out, 'splits.csv'), index=False)
    sz = np.bincount(group)
    base = json.load(open(os.path.join(a.data, 'dataset_summary.json')))
    summary = dict(total_after_dedup=N, exact_duplicates_removed=base['exact_duplicates_removed'],
                   phash_threshold=a.thresh, orb_min_inliers=a.min_inliers, n_groups=int(n_groups), largest_group=int(sz.max()),
                   singleton_groups=int((sz == 1).sum()), images_in_multi_image_groups=int(sz[sz > 1].sum()),
                   per_class=df.label.value_counts().sort_index().to_dict(),
                   per_split=df.split.value_counts().to_dict(),
                   per_class_split=df.groupby(['label', 'split']).size().unstack().to_dict(orient='index'),
                   groups_crossing_splits=int((df.groupby('group').split.nunique() > 1).sum()))
    json.dump(summary, open(os.path.join(a.out, 'dataset_summary.json'), 'w'), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_class_split'}, indent=2))


if __name__ == '__main__':
    main()
