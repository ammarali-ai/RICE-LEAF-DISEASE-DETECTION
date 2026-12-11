"""Duplicate and near-duplicate audit across the train / validation / test splits.

1. Exact duplicates: MD5 of the original image bytes (already removed in prepare_data.py).
2. Perceptual-hash near-duplicates: 64-bit pHash of every image; a pair is a near-duplicate
   if the Hamming distance is <= PHASH_MAX (default 8 of 64 bits).
3. Embedding near-duplicates: cosine similarity >= EMB_THR between ImageNet-pretrained
   EfficientNet-B0 features (NOT the fine-tuned model).
For each validation/test image we record its closest training image under both measures.
Output: results/duplicate_check.json and results/test_flags.csv (used to re-score models
on the test images that have no near-duplicate in training)."""
import argparse, json, os
import imagehash
import numpy as np
import pandas as pd
import torch, timm
import torchvision.transforms.v2 as T
from PIL import Image
from common import load_split
from train_dl import MEAN, STD


def phashes(x):
    return np.array([np.packbits(imagehash.phash(Image.fromarray(i)).hash.flatten()) for i in x])  # [N,8] uint8


def hamming_min(q, ref):
    # q:[n,8] ref:[m,8] -> min hamming distance and argmin per query
    out_d, out_i = [], []
    for i in range(0, len(q), 256):
        d = np.unpackbits(q[i:i + 256, None, :] ^ ref[None, :, :], axis=2).sum(2)
        out_d.append(d.min(1)); out_i.append(d.argmin(1))
    return np.concatenate(out_d), np.concatenate(out_i)


def embed(x):
    m = timm.create_model('efficientnet_b0.ra_in1k', pretrained=True, num_classes=0).eval()
    tf = T.Compose([T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            b = torch.stack([tf(torch.from_numpy(z).permute(2, 0, 1)) for z in x[i:i + 64]])
            out.append(torch.nn.functional.normalize(m(b), dim=1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
    ap.add_argument('--phash_max', type=int, default=8); ap.add_argument('--emb_thr', type=float, default=0.95)
    a = ap.parse_args(); torch.set_num_threads(4)
    X, Y = {}, {}
    for s in ['train', 'val', 'test']:
        X[s], Y[s] = load_split(a.data, s)
    H = {s: phashes(X[s]) for s in X}
    E = {s: embed(X[s]) for s in X}
    res = dict(phash_max_hamming=a.phash_max, embedding_cosine_threshold=a.emb_thr,
               exact_duplicates_removed_before_split=json.load(open(os.path.join(a.data, 'dataset_summary.json')))['exact_duplicates_removed'])
    flags = None
    for s in ['val', 'test']:
        hd, hi = hamming_min(H[s], H['train'])
        sim = (E[s] @ E['train'].T); es, ei = sim.max(1); es, ei = es.numpy(), ei.numpy()
        ph = hd <= a.phash_max; em = es >= a.emb_thr; anyf = ph | em
        res[s] = dict(n=int(len(hd)), phash_near_dup=int(ph.sum()), embedding_near_dup=int(em.sum()),
                      either=int(anyf.sum()), share_either=float(anyf.mean()),
                      same_label_when_flagged=float((Y[s][anyf] == Y['train'][np.where(ph, hi, ei)][anyf]).mean()) if anyf.any() else None,
                      phash_distance_percentiles={str(p): float(np.percentile(hd, p)) for p in [1, 5, 25, 50]},
                      cosine_percentiles={str(p): float(np.percentile(es, p)) for p in [50, 75, 95, 99]})
        if s == 'test':
            flags = pd.DataFrame(dict(label=Y[s], phash_min_dist=hd, cos_max=es, near_dup=anyf))
    flags.to_csv(os.path.join(a.out, 'test_flags.csv'), index=False)
    json.dump(res, open(os.path.join(a.out, 'duplicate_check.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
