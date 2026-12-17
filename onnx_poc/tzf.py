"""Reader for tinyasr .tzf model files (TZF1-TZF7): returns config, text settings, tensors (dequantised to float32) and
the vocabulary. Format read from src/model.rs (`Tensors::parse`, `Ints`); the integer tensors are two's-complement-offset int4
(code + 8, two per byte, low nibble first) or int8, one f32/f16 scale per group of `group` codes in a (padded) row."""
import struct
import sys

import numpy as np


class Tzf:
    def __init__(self, path):
        b = open(path, "rb").read()
        self.magic = b[:4].decode()
        p = 4

        def u8():
            nonlocal p
            v = b[p]
            p += 1
            return v

        def u16():
            nonlocal p
            v = struct.unpack_from("<H", b, p)[0]
            p += 2
            return v

        def u32():
            nonlocal p
            v = struct.unpack_from("<I", b, p)[0]
            p += 4
            return v

        def s():
            nonlocal p
            n = u16()
            v = b[p:p + n].decode("utf-8")
            p += n
            return v

        def align():
            nonlocal p
            p += (4 - p % 4) % 4

        assert self.magic in ("TZF2", "TZF3", "TZF4", "TZF5", "TZF6", "TZF7"), self.magic
        self.cfg, self.text = {}, {}
        for _ in range(u32()):
            k = s()
            self.cfg[k] = struct.unpack_from("<i", b, p)[0]
            p += 4
        for _ in range(u32()):
            k = s()
            self.text[k] = s()
        self.tensors = {}     # name -> float32 array (dequantised)
        self.meta = {}        # name -> dict(bits, group, shape)
        self.count_off = p    # byte offset of the tensor count (a TZF writer patches it)
        for _ in range(u32()):
            k = s()
            integer = u8() == 1
            nd = u8()
            dims = [u32() for _ in range(nd)]
            n = int(np.prod(dims)) if dims else 1
            if not integer:
                align()
                self.tensors[k] = np.frombuffer(b, dtype="<f4", count=n, offset=p).reshape(dims).copy()
                p += 4 * n
                self.meta[k] = {"bits": 32, "group": 0, "shape": dims}
                continue
            bits, group, st = u8(), u32(), u8()
            align()
            rows = dims[0]
            row = -(-(n // rows) // group) * group
            total = rows * row
            nbytes = total if bits == 8 else -(-total // 2)
            raw = np.frombuffer(b, dtype=np.uint8, count=nbytes, offset=p)
            p += nbytes
            align()
            ns = total // group
            if st == 1:
                scale = np.frombuffer(b, dtype="<f2", count=ns, offset=p).astype(np.float32)
                p += 2 * ns
            else:
                scale = np.frombuffer(b, dtype="<f4", count=ns, offset=p).copy()
                p += 4 * ns
            if bits == 8:
                codes = raw.astype(np.int8).astype(np.float32)
            else:
                lo = (raw & 15).astype(np.int16) - 8
                hi = (raw >> 4).astype(np.int16) - 8
                codes = np.empty(raw.size * 2, np.float32)
                codes[0::2], codes[1::2] = lo, hi
                codes = codes[:total]
            w = codes.reshape(rows, row // group, group) * scale.reshape(rows, row // group, 1)
            w = w.reshape(rows, row)[:, : n // rows]
            self.tensors[k] = w.reshape(dims).astype(np.float32)
            self.meta[k] = {"bits": bits, "group": group, "shape": dims}
        self.pieces_off = p   # byte offset of the vocabulary: new tensors are inserted here
        self.pieces = [s() for _ in range(u32())]
        assert p == len(b), (p, len(b))


if __name__ == "__main__":
    t = Tzf(sys.argv[1])
    print(t.magic, len(t.tensors), "tensors", len(t.pieces), "pieces")
