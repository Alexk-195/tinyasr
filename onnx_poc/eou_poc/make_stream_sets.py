"""Build the two streaming test sets of the end-of-turn experiment (inputs of runner_stream.c / stream_analyze.py).

stream2/  90 turns (30 each of clone test_unseen, held-out female and male test_seen: sets neither trained on nor validated on) with 3 s of silence
          appended by the runner: does the sentence close early, and how late?
stream3/  the same 90 turns with a 0.6 s pause inserted at a word boundary inside the first sentence (not after the first word, not in the
          last two words): does the session cut a sentence in two?
Reads the evaluation harness files refs.jsonl and out/shard*.tsv (EVAL_REFS) and writes next to them (EVAL_REFS.parent).
Run:  runner_stream MODEL.tzf silero_vad.onnx de 0 0 100 3 stream2/listK.tsv > stream2/OUTK.jsonl      (K = 0..5, in parallel)
      python stream_analyze.py stream2 OUT     (from the directory that contains stream2/ and stream3/: stream3 lists hold relative paths)
"""
import glob
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import EVAL_REFS  # noqa: E402

root = EVAL_REFS.parent
rows = [json.loads(l) for l in open(EVAL_REFS, encoding="utf-8")]
refs = {r["id"]: r for r in rows}
random.seed(9)
sel = []
for s in ("clone_test_unseen", "ho_nf10_test_seen", "ho_nm06_test_seen"):
    sel += random.sample([r for r in rows if r["set"] == s], 30)
for d in ("stream2", "stream3/audio"):
    (root / d).mkdir(parents=True, exist_ok=True)
fs = [open(root / "stream2" / f"list{k}.tsv", "w") for k in range(6)]
for i, r in enumerate(sel):
    fs[i % 6].write(f"{r['id']}\t{r['path']}\n")
for f in fs:
    f.close()
json.dump({r["id"]: r["text"] for r in sel}, open(root / "stream2" / "refs.json", "w"), ensure_ascii=False)

ids = [r["id"] for r in sel]
words = {}
for fn in glob.glob(str(root / "out" / "shard*.tsv")):
    for line in open(fn, encoding="utf-8"):
        p = line.rstrip("\n").split("\t", 4)
        if len(p) == 5 and p[0] in ids and p[0] not in words:
            words[p[0]] = [w for piece in p[4].split("\x1f") if piece.strip() for w in json.loads(piece)]
random.seed(4)
fs = [open(root / "stream3" / f"list{k}.tsv", "w") for k in range(6)]
n = 0
for uid in ids:
    ws = words[uid]
    ends = [i for i, w in enumerate(ws) if re.search(r"[.?!]$", w["text"])]
    first_end = ends[0] if ends else len(ws) - 1
    if first_end < 3:
        continue
    j = random.randint(1, first_end - 2)
    s = int((ws[j]["end"] + ws[j + 1]["start"]) / 2 * 16000)
    x = np.fromfile(refs[uid]["path"], dtype=np.float32)
    y = np.concatenate([x[:s], np.zeros(int(0.6 * 16000), np.float32), x[s:]])
    fn = f"stream3/audio/{n}.f32"
    y.tofile(root / fn)
    fs[n % 6].write(f"{uid}\t{fn}\n")
    n += 1
for f in fs:
    f.close()
json.dump({r["id"]: r["text"] for r in sel}, open(root / "stream3" / "refs.json", "w"), ensure_ascii=False)
print("stream2:", len(sel), "turns; stream3:", n, "turns with an inserted 0.6 s pause")
