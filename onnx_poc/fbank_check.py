"""fbank_np.py against the Rust fbank (dump/cK.fbank written by parity_dump.rs.txt): max / mean absolute difference per clip."""
import numpy as np

from common import WORK
from fbank_np import fbank

for i, l in enumerate(open(WORK / "clips.tsv", encoding="utf-8")):
    cid, path, _ = l.rstrip("\n").split("\t", 2)
    mine = fbank(np.fromfile(path, dtype=np.float32))
    rust = np.fromfile(WORK / "dump" / f"c{i}.fbank", dtype="<f4").reshape(-1, 80)
    print(i, mine.shape, rust.shape, "max abs diff %.4f, mean abs diff %.6f" % (np.abs(mine - rust).max(), np.abs(mine - rust).mean()))
