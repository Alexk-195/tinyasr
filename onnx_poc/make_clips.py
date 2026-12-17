"""Pick 8 random turns of the evaluation harness (refs.jsonl) for the parity scripts: writes $ONNX_POC_WORK/clips.tsv
(id, raw float32 16 kHz path, reference text)."""
import json
import random

from common import EVAL_REFS, WORK

rows = [json.loads(l) for l in open(EVAL_REFS, encoding="utf-8")]
random.seed(3)
sel = random.sample([r for r in rows if r["set"] in ("clone_dev", "ho_nf10_test_unseen")], 8)
WORK.mkdir(parents=True, exist_ok=True)
(WORK / "clips.tsv").write_text("".join(f"{r['id']}\t{r['path']}\t{r['text']}\n" for r in sel), encoding="utf-8")
print("wrote", WORK / "clips.tsv")
