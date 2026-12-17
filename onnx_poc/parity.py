from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import sys
import warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from tzf import Tzf
from zipformer import Zipformer2
from subsampling import Conv2dSubsampling

torch.set_grad_enabled(False)
t = Tzf(str(TZF_PATH))
c = t.cfg
S = c["n_stacks"]
g = lambda k: tuple(c[f"{k}.{s}"] for s in range(S))
enc_dim = g("encoder_dim")


def build(chunk=-1, left=-1):
    embed = Conv2dSubsampling(in_channels=80, out_channels=enc_dim[0], layer1_channels=8, layer2_channels=32, layer3_channels=128)
    enc = Zipformer2(output_downsampling_factor=2, downsampling_factor=g("downsampling_factor"), encoder_dim=enc_dim,
                     num_encoder_layers=g("num_encoder_layers"), encoder_unmasked_dim=tuple(min(192, d) for d in enc_dim),
                     query_head_dim=g("query_head_dim"), pos_head_dim=g("pos_head_dim"), value_head_dim=g("value_head_dim"),
                     num_heads=g("num_heads"), feedforward_dim=g("feedforward_dim"), cnn_module_kernel=g("cnn_module_kernel"),
                     pos_dim=c["pos_dim"], causal=True, chunk_size=(chunk,), left_context_frames=(left,))
    sd = {}
    for k, v in t.tensors.items():
        if k.startswith("encoder_embed."):
            sd["embed." + k[len("encoder_embed."):]] = torch.from_numpy(v)
        elif k.startswith("encoder."):
            sd["enc." + k[len("encoder."):]] = torch.from_numpy(v)
    m = torch.nn.ModuleDict({"embed": embed, "enc": enc})
    r = m.load_state_dict(sd, strict=True)
    return m.eval()


def encode(m, feats, lang):
    x = torch.from_numpy(feats).unsqueeze(0)            # (1, T, 80)
    xl = torch.tensor([x.shape[1]])
    x, xl = m["embed"](x, xl)                           # (1, T', C)
    x = x + torch.from_numpy(t.tensors["lang_embed.weight"][lang]).view(1, 1, -1)
    out, ol = m["enc"](x.transpose(0, 1), xl)           # (T'', 1, 512)
    return out.transpose(0, 1)[0].numpy()


if __name__ == "__main__":
    m = build()
    D = str(WORK / "dump") + "/"
    for i in range(8):
        feats = np.fromfile(D + f"c{i}.fbank", dtype="<f4").reshape(-1, 80)
        rust = np.fromfile(D + f"c{i}.enc", dtype="<f4").reshape(-1, 512)
        mine = encode(m, feats, 1)
        n = min(len(rust), len(mine))
        a, b = rust[:n], mine[:n]
        cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
        rel = np.linalg.norm(a - b) / np.linalg.norm(a)
        print(f"clip {i}: frames rust {len(rust)} torch {len(mine)}  rel.err {rel:.4f}  mean cos {cos.mean():.5f}  min cos {cos.min():.5f}")
