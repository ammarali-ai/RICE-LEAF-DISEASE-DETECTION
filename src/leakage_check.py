"""Step 5 (robustness check): look for near-duplicate photos shared between the training
and test splits. Burst photos of the same plant can make test scores look better than
they would be on truly new fields. We embed every image with an ImageNet-pre-trained
EfficientNet-B0 (NOT the fine-tuned model), find each test image's most similar training
image (cosine similarity), and re-score every model on the test images that have no
close training neighbour."""
import argparse, json, os
import numpy as np
import torch, timm
import torchvision.transforms.v2 as T
from common import load_split
from train_dl import MEAN, STD


def embed(m, x, tf):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 64):
            b = torch.stack([tf(torch.from_numpy(z).permute(2, 0, 1)) for z in x[i:i + 64]])
            out.append(torch.nn.functional.normalize(m(b), dim=1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
    ap.add_argument('--thr', type=float, default=0.95)
    a = ap.parse_args(); torch.set_num_threads(4)
    m = timm.create_model('efficientnet_b0.ra_in1k', pretrained=True, num_classes=0).eval()
    tf = T.Compose([T.Resize(224, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    xtr, _ = load_split(a.data, 'train'); xte, yte = load_split(a.data, 'test')
    etr, ete = embed(m, xtr, tf), embed(m, xte, tf)
    sim = (ete @ etr.T).max(1).values.numpy()
    np.save(os.path.join(a.out, 'test_max_train_similarity.npy'), sim)
    clean = sim < a.thr
    res = dict(threshold=a.thr, n_test=int(len(sim)), n_near_duplicate=int((~clean).sum()),
               share_near_duplicate=float((~clean).mean()),
               similarity_percentiles={p: float(np.percentile(sim, p)) for p in [5, 25, 50, 75, 95]}, models={})
    for k in ['random_forest', 'svm', 'cnn', 'effnet_b0']:
        p = os.path.join(a.out, f'{k}_metrics.json')
        if not os.path.exists(p):
            continue
        pred_file = os.path.join(a.out, f'{k}_test_pred.npy')
        if os.path.exists(pred_file):
            pred = np.load(pred_file)
            res['models'][k] = dict(acc_all=float((pred == yte).mean()), acc_clean=float((pred[clean] == yte[clean]).mean()),
                                    acc_near_dup=float((pred[~clean] == yte[~clean]).mean()) if (~clean).any() else None)
    json.dump(res, open(os.path.join(a.out, 'leakage_check.json'), 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
