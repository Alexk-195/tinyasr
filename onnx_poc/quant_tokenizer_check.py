"""Two checks that matter for fine-tuning: (1) the vocabulary (`pieces` in the TZF file) can be turned back into a tokenizer: BPE with merge
priority = piece id order reproduces the tokens the model emits; (2) the integer weights can be re-quantised: symmetric per-group
quantisation with scale = absmax / qmax reproduces every dequantised int4 / int8 tensor, so a fine-tuned float model can be written back
as a TZF file (writer not implemented here)."""
import sys

import numpy as np

from common import TZF_PATH, WORK
from tzf import Tzf

t = Tzf(sys.argv[1] if len(sys.argv) > 1 else str(TZF_PATH))
P = t.pieces
LANG = 1                       # fr-de: 'de'
shared, size = t.cfg["shared"], t.cfg["lang_size"]

# ---- (1) tokenizer
rank = {}
for i in list(range(shared + LANG * size, shared + (LANG + 1) * size)):
    if not P[i].startswith("<"):
        rank[P[i]] = i
for i in range(3, shared):
    rank.setdefault(P[i], i)


def bpe(word):
    parts = list("▁" + word)
    while True:
        best = None
        for j in range(len(parts) - 1):
            m = parts[j] + parts[j + 1]
            if m in rank and (best is None or rank[m] < best[0]):
                best = (rank[m], j)
        if best is None:
            break
        parts[best[1]:best[1] + 2] = [parts[best[1]] + parts[best[1] + 1]]
    return [rank.get(p, 2) for p in parts]


ok = n = 0
for k in range(8):
    f = WORK / "dump" / f"c{k}.tokens"
    if not f.exists():
        break
    rt = [int(l.split()[0]) for l in f.read_text().splitlines()[1:] if int(l.split()[0]) != 12]
    text = "".join(P[i] for i in rt).replace("▁", " ").strip()
    ok += [x for w in text.split() for x in bpe(w)] == rt
    n += 1
print(f"BPE by piece-id priority reproduces the emitted tokens of {ok} of {n} clips")


# ---- (2) re-quantisation
def requant(w, bits, group):
    rows = w.shape[0]
    x = w.reshape(rows, -1)
    cols = x.shape[1]
    g = np.pad(x, ((0, 0), (0, -(-cols // group) * group - cols))).reshape(rows, -1, group)
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(g).max(2, keepdims=True)
    scale = np.where(amax == 0, 1, amax / qmax)
    return (np.clip(np.round(g / scale), -qmax - 1, qmax) * scale).reshape(rows, -1)[:, :cols].reshape(w.shape)


worst = {}
for name, m in t.meta.items():
    if m["bits"] in (4, 8):
        w = t.tensors[name]
        worst.setdefault(m["bits"], []).append((np.abs(requant(w, m["bits"], m["group"]) - w).max() / max(np.abs(w).max(), 1e-12), name))
for b, v in worst.items():
    v.sort(reverse=True)
    print(f"int{b}: {len(v)} tensors, worst relative re-quantisation difference {v[0][0]:.1e} ({v[0][1]})")
