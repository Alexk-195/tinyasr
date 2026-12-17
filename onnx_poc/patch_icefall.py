"""The two changes to icefall's zipformer needed to export a full-context (non-streaming) encoder with dynamic length to ONNX
(torch.onnx.export(..., dynamo=False)). Both are exact replacements and fail loudly when the upstream text changed.

1. zipformer.py SimpleDownsample.forward: icefall skips the right-padding to a multiple of the downsampling factor when a causal
   model is traced (it assumes streaming chunks). A full-context encoder must pad for any length: always pad under tracing
   (a zero-length expand when nothing is missing).
2. scaling.py ChunkCausalDepthwiseConv1d._get_chunk_scale: `if chunk_size < kernel_size` is decided at trace time; a graph traced on a
   long recording then asks for a negative zeros() size on recordings shorter than about 2.3 s. Branch-free version.
"""
import sys
from pathlib import Path

d = Path(sys.argv[1])

OLD1 = """        # If we are exporting a streaming model, then we skip the if statement
        if not self.causal or not torch.jit.is_tracing():
            if pad > 0:
                src_extra = src[src.shape[0] - 1 :].expand(
                    pad, src.shape[1], src.shape[2]
                )
                src = torch.cat((src, src_extra), dim=0)
"""
NEW1 = """        # tinyasr ONNX export (onnx_poc/patch_icefall.py): the full-context encoder must pad for any length, so under tracing
        # the padding is always applied (a zero-length expand when pad == 0) instead of being skipped for streaming
        if torch.jit.is_tracing():
            src_extra = src[src.shape[0] - 1 :].expand(pad, src.shape[1], src.shape[2])
            src = torch.cat((src, src_extra), dim=0)
        elif not self.causal or not torch.jit.is_tracing():
            if pad > 0:
                src_extra = src[src.shape[0] - 1 :].expand(
                    pad, src.shape[1], src.shape[2]
                )
                src = torch.cat((src, src_extra), dim=0)
"""
NEW2 = """        # tinyasr ONNX export (onnx_poc/patch_icefall.py): branch-free (the `if chunk_size < kernel_size` of icefall is baked at
        # trace time and gives a negative zeros() size for recordings shorter than the traced one)
        t = chunk_size - self.kernel_size
        t = t * (t > 0)
        channels = left_edge.shape[0]
        pad = torch.zeros(channels, t, device=left_edge.device, dtype=left_edge.dtype)
        left_edge = torch.cat((left_edge, pad), dim=-1)[:, :chunk_size]
        right_edge = torch.cat((pad, right_edge), dim=-1)[:, -chunk_size:]
"""

p = d / "zipformer.py"
s = p.read_text()
if "onnx_poc/patch_icefall.py" not in s:
    assert OLD1 in s, "zipformer.py: expected text not found (upstream changed?)"
    p.write_text(s.replace(OLD1, NEW1, 1))

p = d / "scaling.py"
s = p.read_text()
if "onnx_poc/patch_icefall.py" not in s:
    a = s.index("        if chunk_size < self.kernel_size:\n            left_edge = left_edge[:, :chunk_size]")
    b = s.index("        return 1.0 + (left_edge + right_edge)")
    p.write_text(s[:a] + NEW2 + s[b:])
print("patched", d)
