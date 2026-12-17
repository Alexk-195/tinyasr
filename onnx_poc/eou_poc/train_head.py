"""Train and evaluate the end-of-turn head (tinyasr's `Head`, 250 082 parameters) on frozen fr-de features from features.py.

Architecture = src/model.rs `Head` (eou_head.*): e.0 Linear(512 -> 192) + GELU + learned position vector (50 x 192), att Linear(192 -> 1)
softmax pooling over the valid frames, concat(pooled, last frame) -> 384; d.0 Linear(512 -> 96) + GELU on the decoder output;
concat -> 480; out.0 Linear(480 -> 192) + GELU; out.2 Linear(192 -> 1); sigmoid.
Train: clone-voice turns. Test: clone test_unseen turns, held-out female (nf10) and male (nm06) voices (never seen in training).
Baselines on the same samples: the greedy transcript ends with . ? !  (what the model writes itself).
"""
import glob
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
parts = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(WORK / "eou" / "feat_*.npz")))]
cat = lambda k: np.concatenate([p[k] for p in parts])
ENC, VALID, Y, LAB, META, TXT = cat("enc"), cat("valid"), cat("y"), cat("label"), cat("meta"), cat("text")
split = np.array([m.split("|")[0] for m in META])
kind = np.array([m.split("|")[1] for m in META])
print("samples", len(LAB), {s: int((split == s).sum()) for s in sorted(set(split))})


class Head(nn.Module):
    def __init__(self, k=50, d_enc=512, hd=192, d_dec=512, dd=96):
        super().__init__()
        self.e = nn.Linear(d_enc, hd)
        self.pos = nn.Parameter(torch.zeros(k, hd))
        self.att = nn.Linear(hd, 1)
        self.d = nn.Linear(d_dec, dd)
        self.out0 = nn.Linear(2 * hd + dd, hd)
        self.out2 = nn.Linear(hd, 1)
        self.k = k

    def forward(self, enc, valid, y):                       # enc (N, K, 512) right-aligned, valid (N,), y (N, 512)
        h = nn.functional.gelu(self.e(enc)) + self.pos
        idx = torch.arange(self.k)[None, :]
        mask = idx >= (self.k - valid[:, None])             # True for the valid (right-aligned) frames
        sc = self.att(h).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(sc, -1)
        pooled = (w[..., None] * h).sum(1)
        x = torch.cat([pooled, h[:, -1], nn.functional.gelu(self.d(y))], -1)
        return self.out2(nn.functional.gelu(self.out0(x))).squeeze(-1)


def tens(sel):
    return (torch.from_numpy(ENC[sel].astype(np.float32)), torch.from_numpy(VALID[sel]).long(), torch.from_numpy(Y[sel]),
            torch.from_numpy(LAB[sel]).float())


def auroc(score, lab):
    order = np.argsort(score)
    r = np.empty(len(score)); r[order] = np.arange(1, len(score) + 1)
    pos = lab == 1
    return (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())


tr = split == "train"
Xe, Xv, Xy, Xl = tens(tr)
m = Head()
print("head parameters:", sum(p.numel() for p in m.parameters()))
opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
n = len(Xl)
for ep in range(40):
    m.train()
    perm = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, 64):
        b = perm[i:i + 64]
        loss = nn.functional.binary_cross_entropy_with_logits(m(Xe[b], Xv[b], Xy[b]), Xl[b])
        opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(b)
    if ep % 10 == 9:
        print(f"epoch {ep + 1}: train loss {tot / n:.4f}")
m.eval()
print()
print(f"{'set':14s} {'n':>5s} {'AUROC':>7s} {'acc@0.5':>8s} {'TPR':>6s} {'FPR':>6s} | punctuation rule: acc  TPR  FPR")
for s in ("train", "val_clone", "val_voice_f", "val_voice_m"):
    sel = split == s
    e, v, y, l = tens(sel)
    with torch.no_grad():
        p = torch.sigmoid(m(e, v, y)).numpy()
    lab = l.numpy()
    pred = p > 0.5
    punct = np.array([bool(t.rstrip().endswith((".", "?", "!"))) for t in TXT[sel]])
    f = lambda pr: ((pr == (lab == 1)).mean(), pr[lab == 1].mean(), pr[lab == 0].mean())
    a, tpr, fpr = f(pred)
    pa, ptpr, pfpr = f(punct)
    print(f"{s:14s} {sel.sum():5d} {auroc(p, lab):7.3f} {100 * a:7.1f}% {100 * tpr:5.1f}% {100 * fpr:5.1f}% |   {100 * pa:5.1f}% {100 * ptpr:5.1f}% {100 * pfpr:5.1f}%")
torch.save(m.state_dict(), WORK / "eou" / "head.pt")
