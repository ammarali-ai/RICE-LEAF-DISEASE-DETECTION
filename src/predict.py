"""Predict the disease in one or more rice leaf photos with a trained checkpoint.

Usage: python src/predict.py --ckpt models/effnet_b0_best.pt leaf1.jpg leaf2.jpg
"""
import argparse
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from train_dl import MEAN, STD, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='models/effnet_b0_best.pt')
    ap.add_argument('images', nargs='+')
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    m, _ = build(ck['arch']); S = ck['size']
    m.load_state_dict(ck['state']); m.eval()
    tf = T.Compose([T.Resize((256, 256), antialias=True), T.Resize(S, antialias=True),
                    T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    for p in a.images:
        x = tf(T.functional.pil_to_tensor(Image.open(p).convert('RGB'))).unsqueeze(0)
        with torch.no_grad():
            prob = m(x).softmax(1)[0]
        top = prob.topk(3)
        print(p, ' | '.join(f'{ck["classes"][i]} {v*100:.1f}%' for v, i in zip(top.values.tolist(), top.indices.tolist())))


if __name__ == '__main__':
    main()
