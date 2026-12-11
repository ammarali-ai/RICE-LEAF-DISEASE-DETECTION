"""Grad-CAM heat maps (Selvaraju et al., 2017) showing which leaf regions drove the
EfficientNet-B0 prediction, for a few test images per class."""
import argparse, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch, torch.nn.functional as F
import torchvision.transforms.v2 as T
from common import CLASSES, load_split
from train_dl import MEAN, STD, build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='models/effnet_b0_best.pt')
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    m, _ = build(ck['arch']); S = ck['size']; m.load_state_dict(ck['state']); m.eval()
    acts = {}
    layer = m.conv_head
    layer.register_forward_hook(lambda mod, i, o: acts.__setitem__('a', o))
    layer.register_full_backward_hook(lambda mod, gi, go: acts.__setitem__('g', go[0]))
    tf = T.Compose([T.Resize(S, antialias=True), T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])
    x, y = load_split(a.data, 'test')
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 10, figsize=(20, 4.6))
    for c in range(len(CLASSES)):
        i = rng.choice(np.where(y == c)[0])
        inp = tf(torch.from_numpy(x[i]).permute(2, 0, 1)).unsqueeze(0)
        out = m(inp); pred = out.argmax(1).item()
        m.zero_grad(); out[0, pred].backward()
        w = acts['g'].mean((2, 3), keepdim=True)
        cam = F.relu((w * acts['a']).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x[i].shape[:2], mode='bilinear')[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        axes[0, c].imshow(x[i]); axes[0, c].set_title(f'true: {CLASSES[c]}'.replace('bacterial_', 'bact_'), fontsize=7)
        axes[1, c].imshow(x[i]); axes[1, c].imshow(cam, cmap='jet', alpha=0.45)
        axes[1, c].set_title(f'pred: {CLASSES[pred]}'.replace('bacterial_', 'bact_'), fontsize=7)
    for ax in axes.ravel():
        ax.axis('off')
    fig.tight_layout(); fig.savefig(os.path.join(a.out, 'gradcam_examples.png'), dpi=130)
    print('saved')


if __name__ == '__main__':
    main()
