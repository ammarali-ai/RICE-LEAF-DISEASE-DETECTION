"""Download the Paddy Doctor training data (10-class competition subset) from its public
Hugging Face mirror and verify SHA-256 checksums.
Usage: python scripts/download_data.py --out raw"""
import argparse, hashlib, os, sys, urllib.request

BASE = 'https://huggingface.co/datasets/PawanKapakayala/paddy-disease-classification/resolve/main/data/'
FILES = {
    'train-00000-of-00002-a929229f3aaf7166.parquet': 'b7d85ebcb8b31302dce063b51073fdd61b4c21f269bf9e2db8721131038a9955',
    'train-00001-of-00002-4c2a20b9469e90df.parquet': '7b7a964506db0efe0526223d8863d733a8bc85cbb4ce819414be97636bf8128b',
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', default='raw'); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ok = True
    for name, expected in FILES.items():
        path = os.path.join(a.out, name)
        if not os.path.exists(path) or sha256(path) != expected:
            print('downloading', name, '(about 400 MB)...', flush=True)
            urllib.request.urlretrieve(BASE + name, path)
        got = sha256(path)
        print(name, 'OK' if got == expected else f'CHECKSUM MISMATCH: {got}')
        ok &= got == expected
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
