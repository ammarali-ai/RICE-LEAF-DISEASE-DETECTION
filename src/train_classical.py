"""Step 2: Classical machine learning baselines (SVM and Random Forest)
on hand-crafted colour + texture + shape features.

Features per image (computed on a 128x128 copy):
  * HSV colour histogram: 3 channels x 32 bins            -> 96 values
  * LBP texture histograms (P=8,R=1 and P=16,R=2, uniform) -> 10 + 18 values
  * HOG shape/edge descriptor (16px cells, 2x2 blocks)     -> 1764 values
Hyper-parameters are chosen on the validation split; the test split is used once.
"""
import argparse, json, os, time
import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import hog, local_binary_pattern
from skimage.transform import resize
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from common import SEED, evaluate, load_split


def feats(img):
    im = resize(img, (128, 128), anti_aliasing=True)
    hsv = rgb2hsv(im)
    col = np.concatenate([np.histogram(hsv[..., c], bins=32, range=(0, 1), density=True)[0] for c in range(3)])
    g = (rgb2gray(im) * 255).astype(np.uint8)
    l1 = np.histogram(local_binary_pattern(g, 8, 1, 'uniform'), bins=10, range=(0, 10), density=True)[0]
    l2 = np.histogram(local_binary_pattern(g, 16, 2, 'uniform'), bins=18, range=(0, 18), density=True)[0]
    h = hog(g, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
    return np.concatenate([col, l1, l2, h]).astype(np.float32)


def featurize(x, cache):
    if os.path.exists(cache):
        return np.load(cache)
    f = np.stack(Parallel(n_jobs=4, batch_size=64)(delayed(feats)(i) for i in x))
    np.save(cache, f)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
    a = ap.parse_args()
    F, Y = {}, {}
    for s in ['train', 'val', 'test']:
        x, Y[s] = load_split(a.data, s)
        t = time.time(); F[s] = featurize(x, os.path.join(a.data, f'handcrafted_{s}.npy'))
        print(s, F[s].shape, f'{time.time()-t:.0f}s')
    log = {}
    # --- SVM (RBF kernel) ---
    best = None
    for C in [1, 10, 100]:
        m = make_pipeline(StandardScaler(), SVC(C=C, kernel='rbf', gamma='scale'))
        t = time.time(); m.fit(F['train'], Y['train'])
        acc = (m.predict(F['val']) == Y['val']).mean()
        log[f'svm_C{C}_val_acc'] = float(acc); print('SVM C', C, 'val', round(acc, 4), f'{time.time()-t:.0f}s')
        if best is None or acc > best[0]:
            best = (acc, C, m)
    evaluate(Y['test'], best[2].predict(F['test']), 'svm', a.out,
             extra=dict(features='HSV hist + LBP + HOG (1888-d)', best_C=best[1], val_accuracy=float(best[0]), search=log))
    # --- Random Forest ---
    log, best = {}, None
    for mf in ['sqrt', 0.05]:
        m = RandomForestClassifier(n_estimators=500, max_features=mf, n_jobs=4, random_state=SEED)
        t = time.time(); m.fit(F['train'], Y['train'])
        acc = (m.predict(F['val']) == Y['val']).mean()
        log[f'rf_maxfeat_{mf}_val_acc'] = float(acc); print('RF', mf, 'val', round(acc, 4), f'{time.time()-t:.0f}s')
        if best is None or acc > best[0]:
            best = (acc, mf, m)
    evaluate(Y['test'], best[2].predict(F['test']), 'random_forest', a.out,
             extra=dict(features='HSV hist + LBP + HOG (1888-d)', n_estimators=500, best_max_features=str(best[1]),
                        val_accuracy=float(best[0]), search=log))


if __name__ == '__main__':
    main()
