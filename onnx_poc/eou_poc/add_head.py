"""Write a copy of a TZF file with a trained end-of-turn head (eou_head.* tensors) inserted: `Head::load` finds the tensors by name and the Session
then uses the head (EOU read at 0.24 s / 0.48 s of silence). The tensors are stored as float32 (1 MB); nothing else in the file changes.

Usage: python add_head.py IN.tzf OUT.tzf HEAD.pt"""
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tzf import Tzf  # noqa: E402

src, dst, head = sys.argv[1:4]
t = Tzf(src)
b = open(src, "rb").read()
sd = torch.load(head, map_location="cpu")
names = {"e.0.weight": "e.weight", "e.0.bias": "e.bias", "pos": "pos", "att.weight": "att.weight", "att.bias": "att.bias",
         "d.0.weight": "d.weight", "d.0.bias": "d.bias", "out.0.weight": "out0.weight", "out.0.bias": "out0.bias",
         "out.2.weight": "out2.weight", "out.2.bias": "out2.bias"}
count = struct.unpack_from("<I", b, t.count_off)[0]
out = bytearray(b[:t.pieces_off])
struct.pack_into("<I", out, t.count_off, count + len(names))
for tz, th in names.items():
    arr = sd[th].detach().numpy().astype("<f4")
    name = ("eou_head." + tz).encode()
    out += struct.pack("<H", len(name)) + name
    out += bytes([0])                                   # not an integer tensor (TZF2+ flag)
    out += bytes([arr.ndim]) + b"".join(struct.pack("<I", d) for d in arr.shape)
    out += b"\0" * ((4 - len(out) % 4) % 4)             # float data is 4-byte aligned in the file
    out += arr.tobytes()
out += b[t.pieces_off:]
open(dst, "wb").write(out)
chk = Tzf(dst)
print("wrote", dst, len(out), "bytes;", len(chk.tensors) - len(t.tensors), "tensors added; vocabulary intact:", chk.pieces == t.pieces)
