"""TDT beam search on top of the ONNX models (encoder.onnx, decoder_step_batch.onnx, joiner_batch.onnx): a Python port of tinyasr's
`Model::beam_tdt` (src/model.rs). Runs the same 300 lynx_phoneme turns as bench_onnx.py and compares WER and the hypothesis text with
tinyasr (Rust) at the same beam width.

Usage: python beam_onnx.py [N turns] [beam]   (needs bench_list.tsv from bench_onnx.py and the Rust output of the same list at the same beam:
  runner fr-de.tzf silero_vad.onnx de BEAM 1 bench_list.tsv > bench_rust_beamBEAM.tsv, see convert_to_onnx.md)"""
import json
import math
import re
import sys
import time
import unicodedata

import numpy as np
import onnxruntime as ort

from common import WORK, TZF_PATH, EVAL_REFS  # sets sys.path
from fbank_np import fbank
from tzf import Tzf

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
BEAM = int(sys.argv[2]) if len(sys.argv) > 2 else 4
TDT_MAX_SYM = 5
O = str(WORK / "onnx") + "/"
t = Tzf(str(TZF_PATH))
pieces = t.pieces
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.log_severity_level = 3
enc = ort.InferenceSession(O + "encoder.onnx", opts, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(O + "decoder_step_batch.onnx", opts, providers=["CPUExecutionProvider"])
joi = ort.InferenceSession(O + "joiner_batch.onnx", opts, providers=["CPUExecutionProvider"])
ids_de = np.array(list(range(32)) + list(range(32 + 1024, 32 + 2048)))


def lsm(v):
    m = v.max(-1, keepdims=True)
    return v - (m + np.log(np.exp(v - m).sum(-1, keepdims=True)))


class Hyp:
    __slots__ = ("logp", "toks", "ctx", "h", "c", "out", "pending")

    def __init__(self, logp, toks, ctx, h, c, out, pending):
        self.logp, self.toks, self.ctx, self.h, self.c, self.out, self.pending = logp, toks, ctx, h, c, out, pending

    def copy(self):
        return Hyp(self.logp, list(self.toks), list(self.ctx), self.h, self.c, self.out, self.pending)


def advance_batch(hyps):
    """decoder step for the hypotheses whose newest token has not been fed yet (one batch)."""
    pend = [h for h in hyps if h.pending]
    if not pend:
        return
    ctx = np.array([h.ctx[-2:] for h in pend], np.int64)
    d, h2, c2 = dec.run(None, {"ctx": ctx, "h": np.stack([h.h for h in pend]), "c": np.stack([h.c for h in pend])})
    for k, hy in enumerate(pend):
        hy.out, hy.h, hy.c, hy.pending = d[k], h2[k], c2[k], False


def start_hyp():
    ctx = [0] * 2
    d, h2, c2 = dec.run(None, {"ctx": np.array([ctx], np.int64), "h": np.zeros((1, 512), np.float32), "c": np.zeros((1, 512), np.float32)})
    return Hyp(0.0, [], ctx, h2[0], c2[0], d[0], False)


def beam_tdt(encf, beam):
    T_ = len(encf)
    if T_ == 0:
        return []
    buckets = [[] for _ in range(T_)]
    done = []

    def push(lst, hy):
        for o in lst:
            if [x for x, _ in o.toks] == [x for x, _ in hy.toks]:
                a, b = max(o.logp, hy.logp), min(o.logp, hy.logp)
                o.logp = a + math.log(1.0 + math.exp(b - a))
                return
        lst.append(hy)

    buckets[0] = [start_hyp()]
    for i in range(T_):
        cur = buckets[i]
        buckets[i] = []
        for _ in range(TDT_MAX_SYM + 1):
            if not cur:
                break
            cur.sort(key=lambda h: -h.logp)
            cur = cur[:beam]
            advance_batch(cur)
            stay = []
            logits, dur = joi.run(None, {"enc": encf[i], "dec": np.stack([h.out for h in cur])})
            lt_all, ld_all = lsm(logits), lsm(dur)
            for hi, hy in enumerate(cur):
                lt, ld = lt_all[hi], ld_all[hi]
                kk = min(beam, len(lt))
                top = np.argpartition(-lt, kk - 1)[:kk]
                cand = []
                for k in top:
                    for d, l in enumerate(ld):
                        if ids_de[k] == 0 and d == 0:
                            continue
                        cand.append((hy.logp + lt[k] + l, int(k), d))
                cand.sort(key=lambda x: -x[0])
                for score, k, d in cand[:min(beam, len(cand))]:
                    tid = int(ids_de[k])
                    nh = hy.copy()
                    nh.logp = float(score)
                    if tid != 0:
                        nh.toks.append((tid, i))
                        nh.ctx.append(tid)
                        nh.pending = True
                    if d == 0:
                        push(stay, nh)
                    elif i + d >= T_:
                        push(done, nh)
                    else:
                        push(buckets[i + d], nh)
            cur = stay
        for hy in cur:   # still on this frame after TDT_MAX_SYM zero-duration rounds: forced on by one frame
            advance_batch([hy])
            if i + 1 >= T_:
                push(done, hy)
            else:
                push(buckets[i + 1], hy)
    return max(done, key=lambda h: h.logp).toks if done else []


def norm(s):
    s = unicodedata.normalize("NFC", s).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w]|_", " ", s)).strip()


def edit(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


if __name__ == "__main__":
    refs = {}
    for l in open(EVAL_REFS, encoding="utf-8"):
        r = json.loads(l)
        refs[r["id"]] = r
    ids = [l.split("\t")[0] for l in open(WORK / "bench_list.tsv")][:N]
    rust = {}
    f = WORK / f"bench_rust_beam{BEAM}.tsv"
    if f.exists():
        for l in open(f, encoding="utf-8"):
            p = l.rstrip("\n").split("\t", 4)
            if len(p) == 5:
                rust[p[0]] = " ".join(w["text"] for piece in p[4].split("\x1f") if piece.strip() for w in json.loads(piece))
    we = wr = rw = same = n_cmp = 0
    hyps = {}
    t0 = time.time()
    audio = 0.0
    for k, uid in enumerate(ids):
        x = np.fromfile(refs[uid]["path"], dtype=np.float32)
        feats = fbank(x)
        out, _ = enc.run(None, {"feats": feats[None], "feat_lens": np.array([len(feats)], np.int64)})
        toks = beam_tdt(out[0], BEAM)
        text = "".join(pieces[i] for i, _ in toks if i != 12).replace("▁", " ").strip()
        hyps[uid] = text
        ref = norm(refs[uid]["text"]).split()
        we += edit(ref, norm(text).split()); wr += len(ref); audio += len(x) / 16000
        if uid in rust:
            rw += edit(ref, norm(rust[uid]).split())
            n_cmp += 1
            same += norm(rust[uid]) == norm(text)
        if (k + 1) % 50 == 0:
            print(f"[{k + 1}/{len(ids)}] {time.time() - t0:.0f}s", flush=True)
    dt = time.time() - t0
    print(f"ONNX beam {BEAM}: {len(ids)} turns, {wr} words, WER {100 * we / wr:.2f} %  (1 thread, {dt:.0f}s for {audio:.0f}s audio, RTF {dt / audio:.3f})")
    if n_cmp:
        print(f"tinyasr (Rust) beam {BEAM} on the same turns: WER {100 * rw / wr:.2f} %; identical normalised text on {same} of {n_cmp} turns")
    json.dump(hyps, open(WORK / f"bench_onnx_beam{BEAM}_hyp.json", "w"), ensure_ascii=False)
