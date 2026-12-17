from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import sys
import numpy as np, torch
from tzf import Tzf
from zipformer import Zipformer2
from subsampling import Conv2dSubsampling

t = Tzf(sys.argv[1] if len(sys.argv) > 1 else str(TZF_PATH))
c = t.cfg
S = c["n_stacks"]
g = lambda k: tuple(c[f"{k}.{s}"] for s in range(S))
enc_dim = g("encoder_dim")
print("cfg", {k: v for k, v in c.items() if "." not in k})
embed = Conv2dSubsampling(in_channels=80, out_channels=enc_dim[0], layer1_channels=8, layer2_channels=32, layer3_channels=128)
enc = Zipformer2(output_downsampling_factor=2, downsampling_factor=g("downsampling_factor"), encoder_dim=enc_dim,
                 num_encoder_layers=g("num_encoder_layers"), encoder_unmasked_dim=tuple(min(192, d) for d in enc_dim),
                 query_head_dim=g("query_head_dim"), pos_head_dim=g("pos_head_dim"), value_head_dim=g("value_head_dim"),
                 num_heads=g("num_heads"), feedforward_dim=g("feedforward_dim"), cnn_module_kernel=g("cnn_module_kernel"),
                 pos_dim=c["pos_dim"], causal=True, chunk_size=(c["chunk"],), left_context_frames=(c["left_context"],))
sd = {}
for k, v in t.tensors.items():
    if k.startswith("encoder_embed."):
        sd["embed." + k[len("encoder_embed."):]] = torch.from_numpy(v)
    elif k.startswith("encoder."):
        sd["enc." + k[len("encoder."):]] = torch.from_numpy(v)
model = torch.nn.ModuleDict({"embed": embed, "enc": enc})
res = model.load_state_dict(sd, strict=False)
print("missing", len(res.missing_keys), res.missing_keys[:20])
print("unexpected", len(res.unexpected_keys), res.unexpected_keys[:20])
bad = [k for k, v in model.state_dict().items() if k in sd and tuple(v.shape) != tuple(sd[k].shape)]
print("shape mismatches", bad[:10])
n = sum(p.numel() for p in model.parameters())
print("encoder params in icefall model (M):", n / 1e6)
