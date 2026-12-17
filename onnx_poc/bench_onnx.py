"""WER of the ONNX re-implementation (float, greedy TDT) on a sample of lynx_phoneme eval turns, against tinyasr (Rust, beam 1 and 4)."""
from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import json, random, re, sys, time, unicodedata
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import onnxruntime as ort
from fbank_np import fbank
from tzf import Tzf

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
O = str(WORK / "onnx") + "/"
t = Tzf(str(TZF_PATH))
pieces = t.pieces
opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
enc = ort.InferenceSession(O + "encoder.onnx", opts, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(O + "decoder_step.onnx", opts, providers=["CPUExecutionProvider"])
joi = ort.InferenceSession(O + "joiner.onnx", opts, providers=["CPUExecutionProvider"])
ids_de = np.array(list(range(32)) + list(range(32 + 1024, 32 + 2048)))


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


def greedy(encf):
    ctx = np.zeros(2, np.int64); h = np.zeros(512, np.float32); cc = np.zeros(512, np.float32)
    d, h, cc = dec.run(None, {"ctx": ctx, "h": h, "c": cc})
    toks, i, run = [], 0, 0
    while i < len(encf):
        logits, dur = joi.run(None, {"enc": encf[i], "dec": d})
        tid = int(ids_de[int(logits.argmax())])
        if tid == 0:
            step = 1 + int(dur[1:].argmax()); run = 0
        else:
            step = int(dur.argmax()); toks.append(tid)
            ctx = np.array([ctx[-1], tid], np.int64)
            d, h, cc = dec.run(None, {"ctx": ctx, "h": h, "c": cc})
            run = run + 1 if step == 0 else 0
            if run >= 5:
                step, run = 1, 0
        i += step
    return toks


rows = [json.loads(l) for l in open(str(EVAL_REFS))]
random.seed(11)
sel = random.sample(rows, N)
open(str(WORK / "bench_list.tsv"), "w").write("".join(f"{r['id']}\t{r['path']}\n" for r in sel))
we = wr = 0
t0 = time.time(); audio = 0.0
hyp = {}
for r in sel:
    x = np.fromfile(r["path"], dtype=np.float32)
    f = fbank(x)
    out, ol = enc.run(None, {"feats": f[None], "feat_lens": np.array([len(f)], np.int64)})
    toks = greedy(out[0])
    text = "".join(pieces[i] for i in toks if i != 12).replace("▁", " ")
    hyp[r["id"]] = text
    ref = norm(r["text"]).split(); h = norm(text).split()
    we += edit(ref, h); wr += len(ref); audio += len(x) / 16000
dt = time.time() - t0
print(f"ONNX float greedy: {N} turns, {wr} words, WER {100 * we / wr:.2f} %  (1 thread, {dt:.0f}s for {audio:.0f}s audio, RTF {dt / audio:.3f})")
json.dump(hyp, open(str(WORK / "bench_onnx_hyp.json"), "w"), ensure_ascii=False)
tiny = {}
for l in open(str(EVAL_TINY_ROWS)):
    d = json.loads(l); tiny[d["id"]] = d
e4 = sum(tiny[r["id"]]["w_err"] for r in sel); w4 = sum(tiny[r["id"]]["w_ref"] for r in sel)
print(f"tinyasr beam 4 on the same turns: WER {100 * e4 / w4:.2f} %")
