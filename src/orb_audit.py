"""Second near-duplicate check, aimed at re-shot / shifted / cropped photos of the same
scene that perceptual hashing can miss. For every query image we take its K nearest
reference images by ImageNet EfficientNet-B0 embedding (cosine), then count geometric
matches: ORB keypoints (1,500), Lowe ratio test 0.75, RANSAC homography (8 px). A pair
with >= MIN_INLIERS inliers is treated as the same scene.
Usage: python src/orb_audit.py --data data_group --query test --ref train"""
import argparse, json, os
import cv2
import numpy as np
import pandas as pd
import torch, timm
import torchvision.transforms.v2 as T
from common import load_split
from train_dl import MEAN, STD

orb = cv2.ORB_create(nfeatures=1500)
bf = cv2.BFMatcher(cv2.NORM_HAMMING)


def kp(img):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return orb.detectAndCompute(g, None)


def inliers(a, b):
    (ka, da), (kb, db) = a, b
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return 0
    good = [m for m, n in (p for p in bf.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return len(good) if len(good) < 4 else 0
    src = np.float32([ka[m.queryIdx].pt for m in good]); dst = np.float32([kb[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 8.0)
    return int(mask.sum()) if mask is not None else 0


def embed(x, cache):
    if os.path.exists(cache):
        return torch.load(cache)
    m = timm.create_model('efficientnet_b0.ra_in1k', pretrained=True, num_classes=0).eval()
    tf = T.Compose([T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            out.append(torch.nn.functional.normalize(m(torch.stack([tf(torch.from_numpy(z).permute(2, 0, 1)) for z in x[i:i + 64]])), dim=1))
    e = torch.cat(out); torch.save(e, cache); return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data_group'); ap.add_argument('--out', default='results/group_split')
    ap.add_argument('--query', default='test'); ap.add_argument('--ref', default='train')
    ap.add_argument('--k', type=int, default=10); ap.add_argument('--min_inliers', type=int, default=25)
    a = ap.parse_args(); torch.set_num_threads(2)
    xq, yq = load_split(a.data, a.query); xr, yr = load_split(a.data, a.ref)
    eq = embed(xq, os.path.join(a.data, f'emb_{a.query}.pt')); er = embed(xr, os.path.join(a.data, f'emb_{a.ref}.pt'))
    nn_idx = (eq @ er.T).topk(a.k, dim=1).indices.numpy()
    kr = {}
    best_inl, best_ref = np.zeros(len(xq), int), np.zeros(len(xq), int)
    for i in range(len(xq)):
        kq = kp(xq[i])
        for j in nn_idx[i]:
            if j not in kr:
                kr[j] = kp(xr[j])
            n = inliers(kq, kr[j])
            if n > best_inl[i]:
                best_inl[i], best_ref[i] = n, j
    # random-pair baseline for calibration
    rng = np.random.default_rng(0)
    rand = [inliers(kp(xq[i]), kp(xr[j])) for i, j in zip(rng.integers(0, len(xq), 300), rng.integers(0, len(xr), 300))]
    flag = best_inl >= a.min_inliers
    res = dict(query=a.query, ref=a.ref, k=a.k, min_inliers=a.min_inliers, n_query=int(len(xq)),
               n_flagged=int(flag.sum()), share_flagged=float(flag.mean()),
               flagged_same_label=float((yq[flag] == yr[best_ref[flag]]).mean()) if flag.any() else None,
               inlier_percentiles={str(p): float(np.percentile(best_inl, p)) for p in [50, 75, 90, 95, 99]},
               random_pair_inlier_percentiles={str(p): float(np.percentile(rand, p)) for p in [50, 90, 99]})
    pd.DataFrame(dict(label=yq, best_inliers=best_inl, best_ref=best_ref, orb_flag=flag)).to_csv(
        os.path.join(a.out, f'orb_audit_{a.query}_vs_{a.ref}.csv'), index=False)
    json.dump(res, open(os.path.join(a.out, f'orb_audit_{a.query}_vs_{a.ref}.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
