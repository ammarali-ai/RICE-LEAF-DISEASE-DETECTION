"""Step 1: Decode the Paddy Doctor parquet files, remove exact duplicates,
resize images, and create a fixed stratified train/validation/test split.

Usage: python src/prepare_data.py --parquet_dir <dir with .parquet> --out data
"""
import argparse, hashlib, io, json, os
from collections import Counter
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split

CLASSES = ['bacterial_leaf_blight', 'bacterial_leaf_streak', 'bacterial_panicle_blight',
           'blast', 'brown_spot', 'dead_heart', 'downy_mildew', 'hispa', 'normal', 'tungro']
SEED = 42
SIZE = 256  # stored size; models crop/resize further


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parquet_dir', required=True)
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    img_dir = os.path.join(a.out, 'images')
    rows, seen, dups = [], {}, 0
    files = sorted(f for f in os.listdir(a.parquet_dir) if f.endswith('.parquet'))
    idx = 0
    for f in files:
        t = pq.read_table(os.path.join(a.parquet_dir, f)).to_pandas()
        for _, r in t.iterrows():
            b = r['image']['bytes']
            h = hashlib.md5(b).hexdigest()
            label = CLASSES[int(r['label'])]
            if h in seen:  # exact duplicate file -> keep first copy only
                dups += 1
                continue
            seen[h] = label
            im = Image.open(io.BytesIO(b)).convert('RGB')
            orig = im.size
            im = im.resize((SIZE, SIZE), Image.BILINEAR)
            os.makedirs(os.path.join(img_dir, label), exist_ok=True)
            name = f'{idx:05d}.jpg'
            im.save(os.path.join(img_dir, label, name), quality=95)
            rows.append(dict(path=f'images/{label}/{name}', label=label, label_id=CLASSES.index(label),
                             variety=int(r['variety']), age=int(r['age']), orig_w=orig[0], orig_h=orig[1], md5=h))
            idx += 1
    df = pd.DataFrame(rows)
    tr, tmp = train_test_split(df, test_size=0.30, stratify=df.label, random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp.label, random_state=SEED)
    df['split'] = 'train'
    df.loc[va.index, 'split'] = 'val'
    df.loc[te.index, 'split'] = 'test'
    df.to_csv(os.path.join(a.out, 'splits.csv'), index=False)
    summary = dict(total_after_dedup=len(df), exact_duplicates_removed=dups,
                   per_class=df.label.value_counts().sort_index().to_dict(),
                   per_split=df.split.value_counts().to_dict(),
                   per_class_split=df.groupby(['label', 'split']).size().unstack().to_dict(orient='index'),
                   original_sizes=Counter(f'{w}x{h}' for w, h in zip(df.orig_w, df.orig_h)).most_common(5))
    json.dump(summary, open(os.path.join(a.out, 'dataset_summary.json'), 'w'), indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
