"""Float PyTorch re-implementation of tinyasr's fr-de decoder / joiner / greedy TDT search (from src/model.rs), on top of the
icefall Zipformer2 encoder with the dequantised weights, compared with tinyasr's own greedy tokens (beam 1)."""
from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import sys
import numpy as np, torch
from parity import build, encode, t, c

torch.set_grad_enabled(False)
T = {k: torch.from_numpy(v) for k, v in t.tensors.items()}
pieces = t.pieces
SHARED, SIZE = c["shared"], c["lang_size"]
CONTEXT = c["context"]
TDT_MAX_SYM = 5


def lang_ids(lang):
    first = SHARED + SIZE if (c.get("first_block_all", 1) != 0 or lang == 0) else SHARED
    ids = list(range(first))
    if lang != 0:
        ids += list(range(SHARED + lang * SIZE, SHARED + (lang + 1) * SIZE))
    return torch.tensor(ids)


def lstm_step(x, h, cc):
    g = x @ T["decoder.lstm.weight_ih_l0"].T + T["decoder.lstm.bias_ih_l0"] + h @ T["decoder.lstm.weight_hh_l0"].T + T["decoder.lstm.bias_hh_l0"]
    i, f, gg, o = g.chunk(4)
    cc = torch.sigmoid(f) * cc + torch.sigmoid(i) * torch.tanh(gg)
    h = torch.sigmoid(o) * torch.tanh(cc)
    return h, cc


def decoder_out(ctx, h):
    rows = T["decoder.embedding.weight"][ctx[-CONTEXT:]]                      # (context, 512)
    R = rows.reshape(CONTEXT, 128, 4)                                           # (k, g, i)
    W = T["decoder.conv.weight"].reshape(128, 4, 4, CONTEXT)                    # (g, j, i, k)
    y = torch.relu(torch.einsum("gjik,kgi->gj", W, R).reshape(512))
    y = y + T["decoder.lstm_gate_m.g"] * (T["decoder.lstm_proj.weight"] @ h)
    return y @ T["joiner.decoder_proj.weight"].T + T["joiner.decoder_proj.bias"]


def greedy_tdt(enc, lang):
    ids = lang_ids(lang)
    Wout = T["joiner.output_linear.weight"][ids]
    bout = T["joiner.output_linear.bias"][ids]
    ep = enc @ T["joiner.encoder_proj.weight"].T + T["joiner.encoder_proj.bias"]
    ctx = [0] * CONTEXT
    h = torch.zeros(512); cc = torch.zeros(512)
    h, cc = lstm_step(T["decoder.embedding.weight"][0], h, cc)
    dec = decoder_out(ctx, h)
    toks, i, run = [], 0, 0
    n = ep.shape[0]
    while i < n:
        hj = torch.tanh(ep[i] + dec)
        logit = hj @ Wout.T + bout
        dl = hj @ T["joiner.duration_linear.weight"].T + T["joiner.duration_linear.bias"]
        best = int(logit.argmax())
        tid = int(ids[best])
        if tid == 0:
            d = 1 + int(dl[1:].argmax())
            run = 0
        else:
            d = int(dl.argmax())
            toks.append((tid, i))
            ctx.append(tid)
            h, cc = lstm_step(T["decoder.embedding.weight"][tid], h, cc)
            dec = decoder_out(ctx, h)
            run = run + 1 if d == 0 else 0
            if run >= TDT_MAX_SYM:
                d, run = 1, 0
        i += d
    return toks


def text(toks):
    s = "".join(pieces[i] for i, _ in toks if i != 12)
    return s.replace("▁", " ").strip()


if __name__ == "__main__":
    m = build()
    D = str(WORK / "dump") + "/"
    clips = [l.rstrip("\n").split("\t") for l in open(str(WORK / "clips.tsv"))]
    same = tot = 0
    for i, (cid, path, ref) in enumerate(clips):
        feats = np.fromfile(D + f"c{i}.fbank", dtype="<f4").reshape(-1, 80)
        enc = torch.from_numpy(encode(m, feats, 1))
        mine = greedy_tdt(enc, 1)
        rust = [tuple(map(float, l.split()[:2])) for l in open(D + f"c{i}.tokens").read().splitlines()[1:]]
        rust = [(int(a), int(b)) for a, b in rust]
        match = mine == rust
        same += match; tot += 1
        print(f"clip {i}: tokens torch {len(mine)} rust {len(rust)} identical {match}")
        print("   rust :", text(rust))
        print("   torch:", text(mine))
        print("   ref  :", ref)
    print("identical token sequences:", same, "of", tot)
