"""Sample list for the end-of-turn head proof of concept.

One sample = (audio segment, label). The segment runs from the start of the "turn so far" (the start of the sentence's first word, as
the session's `turn0` after the last sentence end) to a cut point; label 1 = the cut is a sentence end (the speaker has finished,
the session should freeze the sentence), label 0 = the cut is a word boundary inside a sentence (the speaker goes on).
Word times come from tinyasr's own full-file transcript (beam 4) of the evaluation turns; sentence ends are the words ending in . ? !
Splits: train = clone voice (dev + test_seen), val_clone = clone test_unseen, val_voice_f / val_voice_m = held-out voices nf10 / nm06 (dev).
Writes $ONNX_POC_WORK/eou/samples.jsonl.
"""
import glob
import json
import random
import re
from collections import defaultdict

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # onnx_poc/: common, fbank_np, tzf
from common import EVAL_REFS, WORK

OUT = WORK / "eou"
OUT.mkdir(parents=True, exist_ok=True)
SPLITS = {"clone_dev": ("train", 250), "clone_test_seen": ("train", 250), "clone_test_unseen": ("val_clone", 150),
          "ho_nf10_dev": ("val_voice_f", 150), "ho_nm06_dev": ("val_voice_m", 150)}
refs = {}
for l in open(EVAL_REFS, encoding="utf-8"):
    r = json.loads(l)
    refs[r["id"]] = r
words_of = {}
for fn in glob.glob(str(EVAL_REFS.parent / "out" / "shard*.tsv")):
    for line in open(fn, encoding="utf-8"):
        p = line.rstrip("\n").split("\t", 4)
        if len(p) == 5 and p[0] in refs and p[0] not in words_of:
            words_of[p[0]] = [w for piece in p[4].split("\x1f") if piece.strip() for w in json.loads(piece)]
random.seed(7)
by = defaultdict(list)
for uid, r in refs.items():
    if r["set"] in SPLITS and uid in words_of:
        by[r["set"]].append(uid)
n = 0
with open(OUT / "samples.jsonl", "w", encoding="utf-8") as f:
    for s, (split, k) in SPLITS.items():
        ids = sorted(by[s])
        for uid in random.sample(ids, min(k, len(ids))):
            ws = words_of[uid]
            sent_start = 0
            ends = [i for i, w in enumerate(ws) if re.search(r"[.?!]$", w["text"]) or i == len(ws) - 1]
            neg = []
            for si, e in enumerate(ends):
                first = ws[sent_start]
                ctx0 = max(0.0, first["start"] - 0.15)
                nxt = ws[e + 1]["start"] - 0.02 if e + 1 < len(ws) else None
                # positive: the sentence end (cut = start of the next sentence, or the end of the audio)
                f.write(json.dumps({"id": uid, "split": split, "set": s, "path": refs[uid]["path"], "ctx0": ctx0, "cut": nxt, "label": 1, "kind": "sentence_end"}) + "\n"); n += 1
                # negatives: word boundaries inside this sentence (not after its last word)
                inner = list(range(sent_start, e))
                if inner:
                    j = random.choice(inner)
                    f.write(json.dumps({"id": uid, "split": split, "set": s, "path": refs[uid]["path"], "ctx0": ctx0, "cut": ws[j + 1]["start"] - 0.02, "label": 0, "kind": "mid_sentence"}) + "\n"); n += 1
                sent_start = e + 1
print("samples", n, "->", OUT / "samples.jsonl")
