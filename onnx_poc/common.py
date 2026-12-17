"""Paths shared by the onnx_poc scripts (override with environment variables).

ONNX_POC_WORK  work directory: icefall/ (fetched by fetch_icefall.sh), dump/ (Rust reference dumps), onnx/ (exported models),
               clips.tsv; default: ./work next to these files
TZF_PATH       uncompressed recognizer file, e.g. gunzip -k models/fr-de.tzf.gz; default: $ONNX_POC_WORK/fr-de.tzf
EVAL_REFS      refs.jsonl of the evaluation harness (id, path of a raw float32 16 kHz file, text); only bench_onnx.py needs it
EVAL_TINY_ROWS tiny_full.rows.jsonl (tinyasr beam-4 per-turn results of the same harness); only bench_onnx.py needs it
"""
import os
import sys
from pathlib import Path

POC = Path(__file__).resolve().parent
WORK = Path(os.environ.get("ONNX_POC_WORK", POC / "work"))
TZF_PATH = Path(os.environ.get("TZF_PATH", WORK / "fr-de.tzf"))
EVAL_REFS = Path(os.environ.get("EVAL_REFS", Path.home() / "tinyasr_eval_work" / "refs.jsonl"))
EVAL_TINY_ROWS = Path(os.environ.get("EVAL_TINY_ROWS", Path.home() / "tinyasr_eval_work" / "tiny_full.rows.jsonl"))
sys.path[:0] = [str(POC / "shims"), str(WORK / "icefall"), str(POC)]
