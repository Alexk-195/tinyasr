"""Export the reconstructed fr-de model to ONNX: encoder (fbank -> 25 Hz encoder frames), decoder step (stateless conv + LSTM), joiner
(+ duration head); run them with onnxruntime and compare with PyTorch and with tinyasr's greedy tokens."""
from common import POC, WORK, TZF_PATH, EVAL_REFS, EVAL_TINY_ROWS  # noqa: F401 (sets sys.path)
import sys, time
import warnings
warnings.filterwarnings("ignore")
import numpy as np, torch
from parity import build, encode, t, c
from decode_parity import T, lang_ids, text, SHARED, SIZE, CONTEXT, TDT_MAX_SYM, greedy_tdt

OUT = str(WORK / "onnx") + "/"
import os
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False)
LANG = 1


class Encoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("lang", torch.from_numpy(t.tensors["lang_embed.weight"][LANG]).view(1, 1, -1))

    def forward(self, feats, feat_lens):
        x, xl = self.m["embed"](feats, feat_lens)
        x = x + self.lang
        out, ol = self.m["enc"](x.transpose(0, 1), xl)
        return out.transpose(0, 1), ol


class DecoderStep(torch.nn.Module):
    """Stateless conv over the last `context` token ids + LSTM step on the newest token -> joiner decoder projection."""
    def forward(self, ctx, h, cc):                       # ctx (2,) int64, h/cc (512,)
        emb = T["decoder.embedding.weight"]
        x = emb[ctx[-1]]
        g = x @ T["decoder.lstm.weight_ih_l0"].T + T["decoder.lstm.bias_ih_l0"] + h @ T["decoder.lstm.weight_hh_l0"].T + T["decoder.lstm.bias_hh_l0"]
        i, f, gg, o = g.chunk(4)
        cc2 = torch.sigmoid(f) * cc + torch.sigmoid(i) * torch.tanh(gg)
        h2 = torch.sigmoid(o) * torch.tanh(cc2)
        rows = emb[ctx].reshape(CONTEXT, 128, 4)
        W = T["decoder.conv.weight"].reshape(128, 4, 4, CONTEXT)
        y = torch.relu(torch.einsum("gjik,kgi->gj", W, rows).reshape(512))
        y = y + T["decoder.lstm_gate_m.g"] * (T["decoder.lstm_proj.weight"] @ h2)
        dec = y @ T["joiner.decoder_proj.weight"].T + T["joiner.decoder_proj.bias"]
        return dec, h2, cc2


class Joiner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        ids = lang_ids(LANG)
        self.register_buffer("ids", ids)
        self.register_buffer("W", T["joiner.output_linear.weight"][ids].clone())
        self.register_buffer("b", T["joiner.output_linear.bias"][ids].clone())

    def forward(self, enc, dec):                          # enc (512,) encoder frame, dec (512,)
        ep = enc @ T["joiner.encoder_proj.weight"].T + T["joiner.encoder_proj.bias"]
        h = torch.tanh(ep + dec)
        return h @ self.W.T + self.b, h @ T["joiner.duration_linear.weight"].T + T["joiner.duration_linear.bias"]


class DecoderStepBatch(torch.nn.Module):
    """Batched decoder step for beam search: ctx (N, 2) int64 token history, h / cc (N, 512) LSTM state."""
    def forward(self, ctx, h, cc):
        emb = T["decoder.embedding.weight"]
        n = ctx.shape[0]
        x = emb[ctx[:, -1]]
        g = x @ T["decoder.lstm.weight_ih_l0"].T + T["decoder.lstm.bias_ih_l0"] + h @ T["decoder.lstm.weight_hh_l0"].T + T["decoder.lstm.bias_hh_l0"]
        i, f, gg, o = g.chunk(4, dim=-1)
        cc2 = torch.sigmoid(f) * cc + torch.sigmoid(i) * torch.tanh(gg)
        h2 = torch.sigmoid(o) * torch.tanh(cc2)
        rows = emb[ctx].reshape(n, CONTEXT, 128, 4)
        W = T["decoder.conv.weight"].reshape(128, 4, 4, CONTEXT)
        y = torch.relu(torch.einsum("gjik,nkgi->ngj", W, rows).reshape(n, 512))
        y = y + T["decoder.lstm_gate_m.g"] * (h2 @ T["decoder.lstm_proj.weight"].T)
        dec = y @ T["joiner.decoder_proj.weight"].T + T["joiner.decoder_proj.bias"]
        return dec, h2, cc2


class JoinerBatch(Joiner):
    """One encoder frame (512,) against N decoder states (N, 512) -> logits (N, V), durations (N, 5)."""
    pass


if __name__ == "__main__":
    m = build()
    enc_m = Encoder(m).eval()
    D = str(WORK / "dump") + "/"
    feats = np.fromfile(D + "c0.fbank", dtype="<f4").reshape(-1, 80)
    x = torch.from_numpy(feats).unsqueeze(0)
    xl = torch.tensor([x.shape[1]])
    ref_out, _ = enc_m(x, xl)
    t0 = time.time()
    torch.onnx.export(enc_m, (x, xl), OUT + "encoder.onnx", input_names=["feats", "feat_lens"], output_names=["enc", "enc_lens"],
                      dynamic_axes={"feats": {0: "N", 1: "T"}, "feat_lens": {0: "N"}, "enc": {0: "N", 1: "T"}, "enc_lens": {0: "N"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    print("encoder exported in %.0fs, %.1f MB" % (time.time() - t0, os.path.getsize(OUT + "encoder.onnx") / 1e6), flush=True)
    dec_m = DecoderStep().eval()
    torch.onnx.export(dec_m, (torch.zeros(CONTEXT, dtype=torch.int64), torch.zeros(512), torch.zeros(512)), OUT + "decoder_step.onnx",
                      input_names=["ctx", "h", "c"], output_names=["dec", "h_out", "c_out"], opset_version=17, dynamo=False)
    jo = Joiner().eval()
    torch.onnx.export(jo, (torch.zeros(512), torch.zeros(512)), OUT + "joiner.onnx", input_names=["enc", "dec"],
                      output_names=["logits", "durations"], opset_version=17, dynamo=False)
    print("sizes MB:", {f: round(os.path.getsize(OUT + f) / 1e6, 1) for f in os.listdir(OUT)})
    torch.onnx.export(DecoderStepBatch().eval(), (torch.zeros(3, CONTEXT, dtype=torch.int64), torch.zeros(3, 512), torch.zeros(3, 512)),
                      OUT + "decoder_step_batch.onnx", input_names=["ctx", "h", "c"], output_names=["dec", "h_out", "c_out"],
                      dynamic_axes={"ctx": {0: "N"}, "h": {0: "N"}, "c": {0: "N"}, "dec": {0: "N"}, "h_out": {0: "N"}, "c_out": {0: "N"}},
                      opset_version=17, dynamo=False)
    torch.onnx.export(JoinerBatch().eval(), (torch.zeros(512), torch.zeros(3, 512)), OUT + "joiner_batch.onnx", input_names=["enc", "dec"],
                      output_names=["logits", "durations"], dynamic_axes={"dec": {0: "N"}, "logits": {0: "N"}, "durations": {0: "N"}},
                      opset_version=17, dynamo=False)
    print("batched decoder step and joiner exported")
