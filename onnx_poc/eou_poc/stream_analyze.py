"""Analyse the output of runner_stream.c (real-time Session streaming, 3 s of silence after each turn).

Usage: python stream_analyze.py DIR PREFIX      DIR holds refs.json (id -> reference text), listK.tsv (id, raw path), PREFIXK.jsonl (runner output)

Per turn the speech end is taken from the audio (last 20 ms frame above 2 % of the peak).
  final latency      last Commit event (wall time = stream time, the audio is fed in real time) minus the speech end
  inner latency      a Commit that is not the turn's last one: commit time minus its last word's end
  commits / sentences  Commit events against the sentences (. ? !) of the reference: more commits than sentences = a sentence cut in two
  WER                all committed text against the reference (punctuation and case ignored)
"""
import glob
import json
import re
import statistics as st
import sys
import unicodedata

import numpy as np

D, PREFIX = sys.argv[1], sys.argv[2]
refs = json.load(open(D + "/refs.json"))
paths = {}
for fn in glob.glob(D + "/list*.tsv"):
    for l in open(fn):
        a, b = l.rstrip("\n").split("\t")
        paths[a] = b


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


def speech_end(path):
    x = np.fromfile(path, dtype=np.float32)
    f = 320
    e = np.array([np.abs(x[i:i + f]).max() for i in range(0, len(x) - f, f)])
    return (np.where(e > 0.02 * e.max())[0][-1] + 1) * f / 16000.0


final, inner, eou_p = [], [], []
n_commit = n_sent = same = turns = we = wr = 0
for fn in sorted(glob.glob(f"{D}/{PREFIX}*.jsonl")):
    for line in open(fn):
        uid, _, ev = line.rstrip("\n").split("\t", 2)
        events = json.loads(ev)
        com = [(e["t"], x) for e in events for x in e["e"] if x["type"] == "commit"]
        eou_p += [x["p"] for e in events for x in e["e"] if x["type"] == "eou"]
        ref = refs[uid]
        ns = len(re.findall(r"[.?!](\s|$)", ref))
        turns += 1; n_commit += len(com); n_sent += ns; same += len(com) == ns
        se = speech_end(paths[uid])
        for i, (t, x) in enumerate(com):
            (inner if i < len(com) - 1 else final).append(t - (x["words"][-1]["end"] if i < len(com) - 1 else se))
        text = " ".join(w["text"] for _, x in com for w in x["words"])
        rw = norm(ref).split()
        we += edit(rw, norm(text).split()); wr += len(rw)


def s(v):
    if not v:
        return "n=0"
    v = sorted(v)
    return "n=%d median %.2f p10 %.2f p90 %.2f max %.2f" % (len(v), st.median(v), v[int(.1 * len(v))], v[int(.9 * len(v))], v[-1])


print(f"[{PREFIX}] turns {turns}; WER {100 * we / wr:.2f} % ({wr} words); commits {n_commit} for {n_sent} sentences, turns with commits == sentences: {same} of {turns}")
print("  final commit minus speech end (s):", s(final))
print("  inner commit minus last word end (s):", s(inner))
if eou_p:
    print("  eou events:", len(eou_p), "P > 0.5:", sum(p > 0.5 for p in eou_p))
