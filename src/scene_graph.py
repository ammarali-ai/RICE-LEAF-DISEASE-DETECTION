"""Build the same-scene graph over ALL images (used to make the leak-free split).
For each image: its K=10 nearest neighbours by ImageNet EfficientNet-B0 embedding,
then ORB + RANSAC inlier counts for each pair (see orb_audit.py). Saves every
candidate pair with its inlier count to data/scene_pairs.csv."""
import os, sys
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from orb_audit import embed, inliers, kp

DATA = 'data'; K = 10
df = pd.read_csv(os.path.join(DATA, 'splits.csv'))
X = None


def init():
    global X
    X = np.load(os.path.join(DATA, 'all_images.npy'), mmap_mode='r')


def work(args):
    i, nbrs = args
    a = kp(np.asarray(X[i]))
    return [(i, int(j), inliers(a, kp(np.asarray(X[j])))) for j in nbrs if j != i]


if __name__ == '__main__':
    torch.set_num_threads(4)
    allp = os.path.join(DATA, 'all_images.npy')
    if not os.path.exists(allp):
        np.save(allp, np.stack([np.asarray(Image.open(os.path.join(DATA, p)).convert('RGB')) for p in df.path]))
    Xall = np.load(allp, mmap_mode='r')
    E = embed(Xall, os.path.join(DATA, 'emb_all.pt'))
    nn_idx = []
    for i in range(0, len(E), 1000):
        nn_idx.append((E[i:i + 1000] @ E.T).topk(K + 1, dim=1).indices.numpy())
    nn_idx = np.concatenate(nn_idx)
    with Pool(4, initializer=init) as p:
        rows = [r for chunk in p.imap(work, enumerate(nn_idx), chunksize=64) for r in chunk]
    pd.DataFrame(rows, columns=['i', 'j', 'inliers']).to_csv(os.path.join(DATA, 'scene_pairs.csv'), index=False)
    print('pairs', len(rows))
