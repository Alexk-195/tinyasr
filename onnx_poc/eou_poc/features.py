"""Features for the end-of-turn head proof of concept (one worker; run several in parallel with --part K/N).

For every sample: audio[ctx0:cut], trailing silence trimmed (last 20 ms frame above 2 % of the segment peak, +40 ms), then a random
0.24-0.5 s of digital silence (the head was trained on 0-0.5 s of silence after the speech), fbank (numpy), the ONNX encoder (fr-de), the last
50 encoder frames, greedy TDT decode (ONNX decoder step + joiner), and the decoder output BEFORE the joiner projection
(stateless conv output + gated LSTM output after [blank] + the decoded tokens): exactly the two inputs of tinyasr's `Model::head_on`.
Writes $ONNX_POC_WORK/eou/feat_K.npz.
"""
import argparse
import sys
from pathlib import Path
import json
import random

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # onnx_poc/: common, fbank_np, tzf
from common import TZF_PATH, WORK
from fbank_np import fbank
from tzf import Tzf

ap = argparse.ArgumentParser()
ap.add_argument("--part", default="0/1")
a = ap.parse_args()
k, n = map(int, a.part.split("/"))
O = str(WORK / "onnx") + "/"
t = Tzf(str(TZF_PATH))
T = t.tensors
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.log_severity_level = 3
enc = ort.InferenceSession(O + "encoder.onnx", opts, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(O + "decoder_step_batch.onnx", opts, providers=["CPUExecutionProvider"])
joi = ort.InferenceSession(O + "joiner_batch.onnx", opts, providers=["CPUExecutionProvider"])
ids_de = np.array(list(range(32)) + list(range(32 + 1024, 32 + 2048)))
HEAD_K = 50


def greedy(encf):
    ctx = np.zeros((1, 2), np.int64)
    d, h, c = dec.run(None, {"ctx": ctx, "h": np.zeros((1, 512), np.float32), "c": np.zeros((1, 512), np.float32)})
    toks, i, run = [], 0, 0
    while i < len(encf):
        logits, dur = joi.run(None, {"enc": encf[i], "dec": d})
        tid = int(ids_de[int(logits[0].argmax())])
        if tid == 0:
            step, run = 1 + int(dur[0, 1:].argmax()), 0
        else:
            step = int(dur[0].argmax())
            toks.append(tid)
            ctx = np.array([[ctx[0, -1], tid]], np.int64)
            d, h, c = dec.run(None, {"ctx": ctx, "h": h, "c": c})
            run = run + 1 if step == 0 else 0
            if run >= 5:
                step, run = 1, 0
        i += step
    return toks


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def decoder_y(ids):
    """decoder output before the joiner projection: relu(conv(last 2 tokens)) + gate * proj(LSTM state after [blank] + ids)."""
    emb = T["decoder.embedding.weight"]
    ctx = [0, 0] + ids
    rows = emb[ctx[-2:]].reshape(2, 128, 4)
    W = T["decoder.conv.weight"].reshape(128, 4, 4, 2)
    y = np.maximum(np.einsum("gjik,kgi->gj", W, rows).reshape(512), 0)
    h = np.zeros(512, np.float32)
    c = np.zeros(512, np.float32)
    for i in [0] + ids:
        g = emb[i] @ T["decoder.lstm.weight_ih_l0"].T + T["decoder.lstm.bias_ih_l0"] + h @ T["decoder.lstm.weight_hh_l0"].T + T["decoder.lstm.bias_hh_l0"]
        gi, gf, gg, go = np.split(g, 4)
        c = sig(gf) * c + sig(gi) * np.tanh(gg)
        h = sig(go) * np.tanh(c)
    return (y + float(T["decoder.lstm_gate_m.g"]) * (T["decoder.lstm_proj.weight"] @ h)).astype(np.float32)


rows = [json.loads(l) for l in open(WORK / "eou" / "samples.jsonl")]
rows = rows[k::n]
rng = random.Random(100 + k)
E, V, Y, L, META, TXT = [], [], [], [], [], []
for r in rows:
    x = np.fromfile(r["path"], dtype=np.float32)
    s0 = int(r["ctx0"] * 16000)
    s1 = int(r["cut"] * 16000) if r["cut"] is not None else len(x)
    seg = x[s0:max(s1, s0 + 1600)]
    f = 320
    e = np.array([np.abs(seg[i:i + f]).max() for i in range(0, max(len(seg) - f, 1), f)])
    act = np.where(e > 0.02 * e.max())[0]
    end = (act[-1] + 1) * f + 640 if len(act) else len(seg)
    seg = seg[:min(end, len(seg))]
    seg = np.concatenate([seg, np.zeros(int(rng.uniform(0.24, 0.5) * 16000), np.float32)])
    fb = fbank(seg)
    out, _ = enc.run(None, {"feats": fb[None], "feat_lens": np.array([len(fb)], np.int64)})
    out = out[0]
    ids = [i for i in greedy(out) if i != 12]
    nv = min(len(out), HEAD_K)
    last = np.zeros((HEAD_K, 512), np.float32)
    last[HEAD_K - nv:] = out[len(out) - nv:]
    E.append(last.astype(np.float16)); V.append(nv); Y.append(decoder_y(ids)); L.append(r["label"])
    META.append(f"{r['split']}|{r['kind']}|{r['id']}")
    TXT.append("".join(t.pieces[i] for i in ids).replace("\u2581", " ").strip())
np.savez_compressed(WORK / "eou" / f"feat_{k}.npz", enc=np.stack(E), valid=np.array(V), y=np.stack(Y), label=np.array(L), meta=np.array(META), text=np.array(TXT))
print("part", k, "samples", len(rows))
