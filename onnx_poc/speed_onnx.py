"""Speed of the ONNX pipeline (numpy fbank + onnxruntime encoder + Python greedy TDT loop over decoder_step / joiner) on the clips of
$ONNX_POC_WORK/rtf_list.tsv (id<TAB>raw float32 path), for 1-3 encoder threads; the Rust numbers come from `runner` (see convert_to_onnx.md).

Usage: python speed_onnx.py [list.tsv]"""
import sys
import time

import numpy as np
import onnxruntime as ort

from common import WORK, TZF_PATH  # sets sys.path
from fbank_np import fbank
from tzf import Tzf

O = str(WORK / "onnx") + "/"
lst = sys.argv[1] if len(sys.argv) > 1 else str(WORK / "rtf_list.tsv")
t = Tzf(str(TZF_PATH))
ids_de = np.array(list(range(32)) + list(range(32 + 1024, 32 + 2048)))
clips = [np.fromfile(l.rstrip("\n").split("\t")[1], dtype=np.float32) for l in open(lst)]
audio = sum(len(x) for x in clips) / 16000


def session(name, threads):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.log_severity_level = 3
    return ort.InferenceSession(O + name, o, providers=["CPUExecutionProvider"])


def greedy(dec, joi, encf):
    ctx = np.zeros((1, 2), np.int64)
    d, h, c = dec.run(None, {"ctx": ctx, "h": np.zeros((1, 512), np.float32), "c": np.zeros((1, 512), np.float32)})
    i, run, n = 0, 0, 0
    while i < len(encf):
        logits, dur = joi.run(None, {"enc": encf[i], "dec": d})
        tid = int(ids_de[int(logits[0].argmax())])
        if tid == 0:
            step, run = 1 + int(dur[0, 1:].argmax()), 0
        else:
            step = int(dur[0].argmax())
            n += 1
            ctx = np.array([[ctx[0, -1], tid]], np.int64)
            d, h, c = dec.run(None, {"ctx": ctx, "h": h, "c": c})
            run = run + 1 if step == 0 else 0
            if run >= 5:
                step, run = 1, 0
        i += step
    return n


dec, joi = session("decoder_step_batch.onnx", 1), session("joiner_batch.onnx", 1)
for th in (1, 2, 3):
    enc = session("encoder.onnx", th)
    tf = te = ts = 0.0
    for x in clips:
        t0 = time.perf_counter(); f = fbank(x); t1 = time.perf_counter()
        out, _ = enc.run(None, {"feats": f[None], "feat_lens": np.array([len(f)], np.int64)}); t2 = time.perf_counter()
        greedy(dec, joi, out[0]); t3 = time.perf_counter()
        tf += t1 - t0; te += t2 - t1; ts += t3 - t2
    tot = tf + te + ts
    print(f"encoder threads {th}: audio {audio:.1f}s  fbank {tf:.2f}s  encoder {te:.2f}s  greedy loop {ts:.2f}s  total {tot:.2f}s  RTF {tot / audio:.3f}  (encoder alone {te / audio:.3f})")
