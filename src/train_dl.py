"""Step 3: Deep learning models.
  --arch cnn       : a custom 5-block CNN trained from scratch (input 128x128)
  --arch effnet_b0 : transfer learning, EfficientNet-B0 pre-trained on ImageNet, fully fine-tuned (input 224x224)
The checkpoint with the best validation accuracy is kept and evaluated once on the test split.
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn
import torchvision.transforms.v2 as T
from common import CLASSES, SEED, evaluate, load_split

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class SmallCNN(nn.Module):
    """Five conv blocks (conv-BN-ReLU x2, max-pool), global average pooling, dropout, linear head."""
    def __init__(self, n=len(CLASSES), w=(32, 64, 128, 192, 256)):
        super().__init__()
        layers, c = [], 3
        for o in w:
            layers += [nn.Conv2d(c, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                       nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = o
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(c, n))

    def forward(self, x):
        return self.head(self.features(x))


def build(arch):
    if arch == 'cnn':
        return SmallCNN(), 128
    import timm
    return timm.create_model('efficientnet_b0.ra_in1k', pretrained=True, num_classes=len(CLASSES), drop_rate=0.2), 224


class DS(torch.utils.data.Dataset):
    def __init__(self, x, y, tf):
        self.x, self.y, self.tf = x, y, tf
    def __len__(self):
        return len(self.y)
    def __getitem__(self, i):
        return self.tf(torch.from_numpy(self.x[i]).permute(2, 0, 1)), self.y[i]


def run_eval(m, dl, tta=False):
    m.eval(); P, L = [], []
    with torch.no_grad():
        for x, y in dl:
            o = m(x).softmax(1)
            if tta:
                o = o + m(torch.flip(x, dims=[3])).softmax(1)
            P.append(o.argmax(1)); L.append(y)
    return torch.cat(P).numpy(), torch.cat(L).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', choices=['cnn', 'effnet_b0'], required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--data', default='data'); ap.add_argument('--out', default='results')
    ap.add_argument('--models', default='models')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--size', type=int, default=0, help='input size override (0 = model default)')
    ap.add_argument('--tag', default='', help='name used for output files (default = arch)')
    a = ap.parse_args()
    tag = a.tag or a.arch
    torch.manual_seed(a.seed); np.random.seed(a.seed); torch.set_num_threads(4)
    m, S = build(a.arch)
    S = a.size or S
    norm = [T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)]
    tf_train = T.Compose([T.RandomResizedCrop(S, scale=(0.5, 1.0), antialias=True), T.RandomHorizontalFlip(),
                          T.RandomVerticalFlip(), T.RandomRotation(15),
                          T.ColorJitter(0.2, 0.2, 0.2, 0.02)] + norm)
    tf_eval = T.Compose([T.Resize(S, antialias=True)] + norm)
    xs, ys = {}, {}
    for s in ['train', 'val', 'test']:
        xs[s], ys[s] = load_split(a.data, s)
    dl_tr = torch.utils.data.DataLoader(DS(xs['train'], ys['train'], tf_train), a.bs, shuffle=True, num_workers=2,
                                        drop_last=True, persistent_workers=True)
    dl = {s: torch.utils.data.DataLoader(DS(xs[s], ys[s], tf_eval), 64, num_workers=2) for s in ['val', 'test']}
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05 if a.arch == 'cnn' else 1e-4)
    steps = a.epochs * len(dl_tr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    os.makedirs(a.models, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    hist, best, ck = [], -1, os.path.join(a.models, f'{tag}_best.pt')
    last = os.path.join(a.models, f'{tag}_last.pt')
    start, prev_min = 0, 0.0
    if os.path.exists(last):  # resume after an interruption
        st = torch.load(last, weights_only=False)
        m.load_state_dict(st['state']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        hist, best, start = st['hist'], st['best'], st['epoch']
        prev_min = hist[-1]['minutes'] if hist else 0.0
        torch.manual_seed(a.seed + start)
        print('resumed at epoch', start, flush=True)
    t0 = time.time() - prev_min * 60
    for ep in range(start, a.epochs):
        m.train(); tl, tc, n = 0., 0, 0
        for x, y in dl_tr:
            opt.zero_grad(); o = m(x); l = crit(o, y); l.backward(); opt.step(); sched.step()
            tl += l.item() * len(y); tc += (o.argmax(1) == y).sum().item(); n += len(y)
        p, t = run_eval(m, dl['val']); va = float((p == t).mean())
        hist.append(dict(epoch=ep + 1, train_loss=tl / n, train_acc=tc / n, val_acc=va, minutes=(time.time() - t0) / 60))
        print(json.dumps(hist[-1]), flush=True)
        if va > best:
            best = va; torch.save(dict(arch=a.arch, size=S, state=m.state_dict(), classes=CLASSES), ck)
        json.dump(hist, open(os.path.join(a.out, f'{tag}_history.json'), 'w'), indent=2)
        torch.save(dict(state=m.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), hist=hist, best=best,
                        epoch=ep + 1), last)
    m.load_state_dict(torch.load(ck, weights_only=False)['state'])
    # test-time augmentation (horizontal flip) is decided on the VALIDATION set only
    pv, tv = run_eval(m, dl['val']); pvf, _ = run_eval(m, dl['val'], tta=True)
    use_tta = bool((pvf == tv).mean() > (pv == tv).mean())
    p, t = run_eval(m, dl['test'], tta=use_tta)
    evaluate(t, p, tag, a.out, extra=dict(arch=a.arch, seed=a.seed, tta_used=use_tta,
                                          val_acc_no_tta=float((pv == tv).mean()), val_acc_tta=float((pvf == tv).mean()),val_accuracy=best, best_epoch=int(np.argmax([h['val_acc'] for h in hist]) + 1),
                                              epochs=a.epochs, input_size=S, lr=a.lr, batch_size=a.bs,
                                              params=sum(q.numel() for q in m.parameters()),
                                              train_minutes_cpu=round((time.time() - t0) / 60, 1)))


if __name__ == '__main__':
    main()
