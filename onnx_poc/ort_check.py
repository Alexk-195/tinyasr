"""Run the exported ONNX models (onnxruntime, CPU) on the dumped clips: encoder parity vs tinyasr's encoder output, then the greedy
TDT loop with the ONNX decoder step and joiner; compare token sequences with tinyasr's."""
from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import sys, time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import onnxruntime as ort
from tzf import Tzf

O = str(WORK / "onnx") + "/"
D = str(WORK / "dump") + "/"
t = Tzf(str(TZF_PATH))
pieces = t.pieces
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
enc = ort.InferenceSession(O + "encoder.onnx", opts, providers=["CPUExecutionProvider"])
dec = ort.InferenceSession(O + "decoder_step.onnx", opts, providers=["CPUExecutionProvider"])
joi = ort.InferenceSession(O + "joiner.onnx", opts, providers=["CPUExecutionProvider"])
ids_de = np.array(list(range(32)) + list(range(32 + 1024, 32 + 2048)))


def text(toks):
    return "".join(pieces[i] for i, _ in toks if i != 12).replace("▁", " ").strip()


def greedy(encf):
    ctx = np.zeros(2, np.int64)
    h = np.zeros(512, np.float32); cc = np.zeros(512, np.float32)
    # the start state has seen a blank: step on blank (ctx stays [0, 0])
    d, h, cc = dec.run(None, {"ctx": ctx, "h": h, "c": cc})
    toks, i, run = [], 0, 0
    while i < len(encf):
        logits, dur = joi.run(None, {"enc": encf[i], "dec": d})
        tid = int(ids_de[int(logits.argmax())])
        if tid == 0:
            step = 1 + int(dur[1:].argmax()); run = 0
        else:
            step = int(dur.argmax())
            toks.append((tid, i))
            ctx = np.array([ctx[-1], tid], np.int64)
            d, h, cc = dec.run(None, {"ctx": ctx, "h": h, "c": cc})
            run = run + 1 if step == 0 else 0
            if run >= 5:
                step, run = 1, 0
        i += step
    return toks


same = 0
clips = [l.rstrip("\n").split("\t") for l in open(str(WORK / "clips.tsv"))]
for i, (cid, path, ref) in enumerate(clips):
    feats = np.fromfile(D + f"c{i}.fbank", dtype="<f4").reshape(-1, 80)
    t0 = time.time()
    t0 = time.time()
    out, ol = enc.run(None, {"feats": feats[None], "feat_lens": np.array([len(feats)], np.int64)})
    t_enc = time.time() - t0
    out = out[0]
    rust = np.fromfile(D + f"c{i}.enc", dtype="<f4").reshape(-1, 512)
    rel = np.linalg.norm(rust - out) / np.linalg.norm(rust)
    toks = greedy(out)
    rt = [tuple(map(int, l.split()[:2])) for l in open(D + f"c{i}.tokens").read().splitlines()[1:]]
    same += toks == rt
    print(f"clip {i}: enc frames {out.shape[0]} (rust {len(rust)}) rel.err {rel:.4f}  onnx encoder {t_enc:.2f}s for {len(feats)/100:.1f}s audio  tokens identical {toks == rt}")
    if toks != rt:
        print("   rust:", text(rt)); print("   onnx:", text(toks))
print("identical token sequences:", same, "of", len(clips))
