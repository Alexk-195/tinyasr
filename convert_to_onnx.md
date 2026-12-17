# Converting tinyasr weights to ONNX, and to PyTorch for continued training or fine-tuning

Date: 2026-12-17. Checked on the model `fr-de` (Zipformer2, TZF5) with the tree of this branch. Everything below was run, not only read from
the code; section 7 lists what was not tested.

## 1. Answer

- **ONNX inference model: yes, already working.** The `.tzf` weights can be dequantised to float32 and loaded without any renaming into
  icefall's stock `Zipformer2` + `Conv2dSubsampling` (0 missing, 0 unexpected keys, no shape mismatch). That float model was exported to ONNX
  (encoder, decoder step, joiner) and run with onnxruntime. Its output matches tinyasr: the encoder output differs by 1.4-1.6 % relative
  (cosine 0.9999) from the Rust encoder, which runs int8 activations; greedy token sequences are identical on 6 of 8 test turns and the other
  two differ by one token; WER on 300 lynx_phoneme eval turns is 2.21 % (ONNX, greedy) against 2.24 % (tinyasr, beam 1), and 1.90 % (ONNX, beam 4)
  against 1.96 % (tinyasr, beam 4). The beam search is a Python port of `beam_tdt` that runs on top of the batched ONNX decoder and joiner
  (section 3a); on 291 of the 300 turns it gives the same text as tinyasr. Speed is about the same as the Rust implementation on one thread
  (section 3b).
- **Continuing training or fine-tuning: possible, but in PyTorch, not in ONNX.** ONNX is the wrong container for training. The float PyTorch
  model that was exported *is* the starting point for fine-tuning. What is missing is the training side: a TDT loss, the training pipeline and
  a writer that turns a fine-tuned float model back into a `.tzf` (details and effort in section 5). The three things that could have blocked
  it were checked and do not: the vocabulary can be turned back into a tokenizer, the integer weights can be re-quantised bit-exactly, and the
  encoder is a published architecture (icefall) with a published training recipe.
- **Scope.** This holds for the 12 Zipformer2 files (`ar`, `en-es-it-pt`, `en-fa`, `en-km`, `en-ru-uk`, `fr-de`, `hi-mr-ur`, `id-ms`, `pl-cs-sk`,
  `tr-az`, `uz`, `zh`). The 26 Zapformer files (`ja`, `ko`, `fa`, `he`, `vi`, ...) are a custom architecture with no public PyTorch source:
  not covered (section 6).

## 2. What the file contains (read with `onnx_poc/tzf.py`)

`fr-de.tzf` (TZF5): 794 tensors, about 62.0 M parameters (56.9 M encoder + front end, 3.4 M decoder, 1.6 M joiner, the rest small).
Integer tensors: 361 in int4 (groups of 64 weights), 16 in int8; norms, biases and scalars stay f32.

| Part | Tensors | Matches |
|---|---|---|
| Front end | `encoder_embed.conv.{0,4,7}`, `.convnext.*`, `.out`, `.out_norm` | icefall `Conv2dSubsampling` (channels 8/32/128, ConvNeXt) |
| Encoder | `encoder.encoders.{s}.layers.{l}.{feed_forward1..3, self_attn_weights, self_attn1/2, nonlin_attention, conv_module1/2, bypass*, norm}`, `.downsample.bias`, `.out_combiner.bypass_scale`, `encoder.downsample_output.bias` | icefall `Zipformer2` with `causal=True`; same key names, same shapes. The scaled layers are already folded (plain weights, no `weight_scale`) |
| Language vector | `lang_embed.weight` (16 x 192, 2 rows used) | not in icefall; added to every front-end frame |
| Decoder | `decoder.embedding`, `decoder.conv` (grouped, 2 taps), `decoder.lstm.*`, `decoder.lstm_proj`, `decoder.lstm_gate_m.g` | not in icefall: stateless conv decoder plus a gated LSTM over the token history |
| Joiner | `joiner.encoder_proj`, `joiner.decoder_proj`, `joiner.output_linear` (2080), `joiner.duration_linear` (5) | transducer joiner with a TDT duration head (not in icefall) |
| Vocabulary | `pieces` (2080 strings) | 32 shared + 1024 per language; `de` is ids 0-31 and 1056-2079 |

fr-de has no end-of-turn head tensors. The settings (`n_stacks 6`, dims 192/256/384/512/384/256, `chunk 32`, `left_context 128`, ...) are read from the
file header; a model definition is built from them (`load_check.py`).

Dequantisation (`Ints::f32`, `model.rs`): code (int8, or int4 offset by 8, low nibble first) times the scale of its group. The reader in
`onnx_poc/tzf.py` does this vectorised and reaches the end of the file exactly.

## 3. What was done and what it showed

| Step | Script | Result |
|---|---|---|
| Strict load of the dequantised weights into icefall `Zipformer2` | `load_check.py` | 0 missing, 0 unexpected, 0 shape mismatches on `fr-de` and on all 11 other Zipformer2 files; 56.93 M parameters |
| Front end in numpy | `fbank_np.py`, `fbank_check.py` | matches Rust `Fbank` to 5e-4 absolute (mean 1e-6) |
| Encoder parity, PyTorch float vs Rust (`parity_dump.rs.txt` in a scratch copy) | `parity.py` | frame counts equal; relative error 1.4-1.6 %, cosine 0.9999 (min 0.9987) on 8 turns |
| Decoder, joiner and greedy TDT search re-implemented from `model.rs` | `decode_parity.py` | token ids and frames identical on 6 of 8 turns; clip 5 "Belvu" vs "Belvue", clip 7 same text with different frame times |
| ONNX export (encoder, decoder step, joiner) | `export_onnx.py` | encoder 231 MB, decoder step 14.8 MB, joiner 3.2 MB (fp32); dynamic length |
| ONNX run, onnxruntime CPU | `ort_check.py` | same numbers as PyTorch: encoder 0.14-0.29 s for 6-10 s of audio on 1 thread; 30 s of audio 0.47 s |
| Beam 4 on the ONNX models | `beam_onnx.py` | WER 1.90 % against 1.96 % for Rust beam 4 on the same 300 turns; identical normalised text on 291 of 300 turns |
| Eval on 300 random turns of the lynx_phoneme sets | `bench_onnx.py` | WER 2.21 % (ONNX float greedy, 3 258 words, RTF 0.033 incl. fbank and the Python search loop on 1 thread); tinyasr beam 1 2.24 %, beam 4 1.96 % |
| Tokenizer | `quant_tokenizer_check.py` | BPE with merge priority = piece id reproduces the tokens the model emits on 8 of 8 turns (about 270 tokens); greedy longest-match does not (2 of 8) |
| Re-quantisation | `quant_tokenizer_check.py` | symmetric per-group scale = absmax / qmax reproduces all 377 integer tensors (int8 exactly, int4 to 7.7e-8 relative) |

The 1.4-1.6 % encoder difference and the one-token differences are what is expected from the shipped runtime: tinyasr runs int8 activations in its
integer kernels (`kernels.rs`), the float model does not. The WER is the same within noise (300 turns, 3 258 words).

### 3a. Beam search on the ONNX models

Yes: ONNX only holds the three network functions; the search (greedy or beam) is host code. `beam_onnx.py` is a port of `Model::beam_tdt`
(`model.rs`): hypotheses wait in buckets by the encoder frame they are on; each step scores the `beam` best tokens times the 5 durations; duration 0
keeps the hypothesis on the frame (at most 5 rounds, then it is moved on by one frame); equal token sequences are merged by log-add; the best finished
hypothesis wins. For this the export also writes `decoder_step_batch.onnx` and `joiner_batch.onnx`, which take N hypotheses at once (dynamic N).
Result on the 300 turns of the sample (same turns for all rows):

| Decoder | WER | Notes |
|---|---|---|
| tinyasr (Rust), beam 1 (greedy) | 2.24 % | |
| ONNX float, greedy | 2.21 % | `bench_onnx.py` |
| tinyasr (Rust), beam 4 | 1.96 % | the library default for file mode |
| ONNX float, beam 4 | 1.90 % | `beam_onnx.py`; same text as Rust on 291 of 300 turns; the 9 others differ in a single word each (ONNX right on 4, Rust right on 2, both wrong on 3) |

The WER difference between the two beam-4 runs (0.06 points = 2 words of 3 258) is within noise. The differing words are near-ties
(for example `lebt`/`lebte`, `widerruft`/`widerruf`, `Saft`/`saf`), consistent with float against int8-activation numerics; there is no systematic loss.

### 3b. Speed of the ONNX pipeline against the Rust implementation

Same machine (AMD Ryzen 5 5600G, 6 cores, quiet: load average below 1 during the runs), same 40 turns (261.2 s of audio), whole recordings,
offline mode, real-time factor = processing time / audio time (lower is faster). Rust: `runner` over the C API, `tinyasr_file_new` + `tinyasr_file_next`
(includes Silero VAD, cutting at pauses, int4/int8 kernels). ONNX: `speed_onnx.py` = numpy fbank + onnxruntime fp32 encoder (intra-op threads as
given) + the Python greedy loop (decoder and joiner always on 1 thread). Beam 4 on 300 turns for the last row.

| Threads | Rust beam 1 | Rust beam 4 | ONNX greedy (total) | ONNX encoder alone |
|---|---|---|---|---|
| 1 | 0.035 | 0.041 | 0.032 | 0.028 |
| 2 | - | 0.025 | 0.023 | 0.020 |
| 3 | 0.017 | 0.020 | 0.022 | 0.018 |

- **One thread: the same speed.** The fp32 ONNX pipeline (RTF 0.032) is as fast as the Rust code with int4 weights (0.035 beam 1). Beam 4 costs the Rust
  code 0.006 and the Python port 0.017 more (ONNX beam 4 on 300 turns: RTF 0.049, 1 thread, incl. fbank and the Python search loop, against 0.041 for Rust beam 4).
- **More threads: Rust scales better.** Rust gets to 0.017-0.020 with 3 threads (about 2x), ONNX only to 0.022 (about 1.45x): onnxruntime parallelises the
  encoder, but the Python search loop stays on one thread (0.65 s of the 5.7 s) and the numpy fbank too (0.3 s).
- **Memory and size:** ONNX fp32 needs the 231 MB encoder plus 18 MB for decoder and joiner (against 37 MB file / about 46 MB RAM in Rust). Quantising the ONNX
  encoder (int8) is possible but was not done; the Rust numbers rely on that.
- **What the comparison does not show:** the Rust figures include VAD and sentence cutting, the ONNX figures do not; both are file-mode (full-context),
  not streaming; single machine, one run per setting (differences of a few percent are noise).

## 4. How to reproduce

```
cd onnx_poc
export ONNX_POC_WORK=~/tinyasr_onnx_poc            # work directory (default ./work)
mkdir -p $ONNX_POC_WORK && gunzip -kc ../models/fr-de.tzf.gz > $ONNX_POC_WORK/fr-de.tzf
./fetch_icefall.sh                                  # icefall zipformer sources + the two patches below
python load_check.py                                # strict load: expects 0 missing / 0 unexpected
python export_onnx.py                               # needs the Rust dumps for the example input (parity_dump.rs.txt), see below
python ort_check.py
python beam_onnx.py 300 4                           # beam search; needs bench_list.tsv (bench_onnx.py) and the Rust output at beam 4
python speed_onnx.py                                # speed; needs rtf_list.tsv (id <TAB> raw float32 path)
```
Python environment used: torch 2.x (CPU), onnx 1.23, onnxruntime 1.32, numpy. `k2` and `icefall.utils` are replaced by small stand-ins in
`onnx_poc/shims/` (only the two swoosh activations and `torch_autocast` are needed on the inference path).

`export_onnx.py`, `ort_check.py`, `parity.py` and `decode_parity.py` read the clip list and the Rust reference dumps from `$ONNX_POC_WORK`:
`make_clips.py` writes `clips.tsv` (it needs the evaluation harness `refs.jsonl`, see `common.py`); `parity_dump.rs.txt` is a scratch test that is
appended to a *copy* of the tree (not to this repository) and writes `dump/cK.fbank`, `.enc` and `.tokens`. Any other float32 16 kHz recordings
work the same way.

### Two patches to icefall were needed (`patch_icefall.py`)

1. `zipformer.py`, `SimpleDownsample.forward`: icefall skips the right-padding to a multiple of the downsampling factor when a *causal* model is
   traced (it assumes streaming chunks). A graph traced that way only works for lengths that need no padding (the first test failed on
   the third turn with a Reshape error). The patch always pads under tracing.
2. `scaling.py`, `ChunkCausalDepthwiseConv1d._get_chunk_scale`: the `if chunk_size < kernel_size` is decided when tracing; a graph traced on a long recording
   asked for a negative `zeros()` size on anything shorter than about 2.3 s. Replaced by a branch-free version.

After both, lengths from 20 to 999 feature frames (0.2-10 s) and 3 000 frames (30 s) run without error. `torch.onnx.export` must be called with `dynamo=False`
(the default `torch.export` path fails on the data-dependent length arithmetic in the front end).

## 5. Continuing training / fine-tuning: what is there and what is missing

Available now:

- A float PyTorch model with the exact shipped weights (`parity.py`, `decode_parity.py`); the same encoder code that icefall trains
  (`egs/librispeech/ASR/zipformer`, streaming recipe with `--causal 1`, `chunk_size`, `left_context_frames`), including its `finetune.py`.
- The tokenizer (BPE by piece-id order) and the front end (fbank in numpy, validated).
- A way back to the shipped format: the container layout is documented in `architecture.md` and read by `tzf.py`; the re-quantisation recipe
  reproduces all integer tensors, so a writer for a fine-tuned model is a small job.

Missing, in order of effort:

1. **TDT loss and training loop** (largest item). The model is a token-and-duration transducer (`joiner.duration_linear`, 5 durations).
   icefall's recipes use plain RNN-T / pruned RNN-T and do not provide a TDT loss. An implementation exists in NVIDIA NeMo (Apache-2.0); the loss
   hyper-parameters used for training (sigma, duration weight) are not in this repository. The check to do first: the loss of the pretrained model on correct transcripts of
   held-in data must be low. The shipped code names the training-side files (`tdt_decode.py`, `eou_head.py`, `export_tzf.py` in comments of
   `model.rs`) but they are not in the tree.
2. **Hybrid decoder in the training graph**: a gated LSTM over the whole history was added to the stateless decoder; the training forward pass has to
   run it over `[blank] + labels` (the start state has seen a blank, `Decoding::new`). `decode_parity.py` shows the inference form.
3. **Data and text conventions**: the model writes cased, punctuated text with `<blk>` first in every language block. Fine-tuning data must use the same
   conventions, otherwise punctuation and casing degrade. Per language only the shared block plus that language's block may be trained
   (for `de`: ids 0-31 and 1056-2079; the Rust `Joiner::out` does the same restriction).
4. **Streaming behaviour**: the shipped model is trained for chunks of 32 frames (640 ms) with 128 frames of left context, and tinyasr uses the same weights
   for the live streaming pass and for the full-context pass. Fine-tuning must train with the same chunk masks (icefall supports this) or the
   live mode will drift away from the file mode.
5. **Writer**: float model -> `.tzf` (quantise as above, write tensors in the order of the header, keep `cfg`/`text`/`pieces`). Straightforward; it
   was not written here. Quantisation-aware training is optional: the shipped model already runs at int4 weights, and the PyTorch baseline equals
   that quality (section 3).
6. **Regression test**: the Rust parity dump (`parity_dump.rs.txt`) plus the evaluation harness give a before/after check.

Rough effort for a first end-to-end fine-tune of `fr-de` on a small German set: 2-4 days (loss and loop, data pipeline, writer, parity check);
more if quantisation-aware training or a second language is added.

Risks and caveats:

- The original float weights are gone; the shipped int4 weights are the best available start. Fine-tuning from them is fine for adaptation, not a
  substitute for the original training run.
- Fine-tuning on little data can cause forgetting (general German, punctuation). Keep a replay set and compare against the baseline numbers in the
  evaluation (`~/compare_tinyasr_lynx.md`: 2.28 % WER on the lynx_phoneme sets).
- Licence: tinyasr and its model files are GPL-3.0-or-later; the icefall code is Apache-2.0; the models were trained on YODAS v3 (CC BY 3.0). A
  fine-tuned model derived from the weights is a derivative of the GPL files.
- ONNX itself: the exported models are fp32 (231 MB encoder against 37 MB of the `.tzf`). Re-quantisation to int8/int4 for ONNX is a separate
  step that was not done here.

## 6. Other model files

- **Zipformer2, 12 files:** the strict load works on all of them with one configuration; the decode path was verified only on `fr-de`. Differences
  to expect: `zh` and `uz` have a larger vocabulary or more languages; some files (en-es-it-pt style) carry an end-of-turn head and a per-language
  decoder vector (`lang_dec`, TZF4+), which the reconstruction in `decode_parity.py` does not implement.
- **Zapformer, 26 files** (`arch = 1`, TZF7): 4 stacks, no icefall equivalent (relative-position basis from triangular-window transforms, causal sequence
  norm, residual scale 0.25). The only definition is `src/zapformer.rs`; a PyTorch port would be a separate project (about 830 lines to read, no
  reference implementation to compare against except tinyasr itself).
- **`silero_vad.onnx`** is already ONNX. **`tinypar`** and **`tinylid`** (own formats) were not looked at.

## 7. Not tested

- The streaming encoder (cached state) in ONNX. The same weights and architecture fit icefall's `export-onnx-streaming.py`, but it was not run and its
  output not compared with the Rust streaming path.
- End-of-turn head; `lang_dec`; Zipformer2 files other than `fr-de` beyond the strict load; the ONNX pipeline on the live (streaming) path.
- Any training step, the TDT loss, a `.tzf` writer.
- Accuracy of an int8 or int4 ONNX export.

## 8. Files (`onnx_poc/`)

| File | Purpose |
|---|---|
| `common.py` | paths (environment variables `ONNX_POC_WORK`, `TZF_PATH`, `EVAL_REFS`, `EVAL_TINY_ROWS`) |
| `tzf.py` | TZF reader, dequantises to float32 |
| `fetch_icefall.sh`, `patch_icefall.py` | fetch icefall sources and apply the two export patches |
| `shims/` | stand-ins for `k2` (swoosh) and `icefall.utils` |
| `load_check.py` | strict load into icefall `Zipformer2` (argument: a `.tzf` file) |
| `fbank_np.py`, `fbank_check.py` | Kaldi-style fbank in numpy and its comparison with the Rust one |
| `parity.py`, `decode_parity.py` | encoder parity, decoder / joiner / greedy TDT re-implementation and token comparison |
| `export_onnx.py`, `ort_check.py` | ONNX export and onnxruntime check |
| `bench_onnx.py` | WER of the ONNX pipeline (greedy) on a sample of the lynx_phoneme eval turns |
| `beam_onnx.py` | TDT beam search (port of `beam_tdt`) on the ONNX models; WER and agreement with the Rust output at the same beam |
| `speed_onnx.py` | speed of the ONNX pipeline (fbank, encoder, greedy loop) for 1-3 threads |
| `quant_tokenizer_check.py` | tokenizer reconstruction and re-quantisation check |
| `make_clips.py`, `parity_dump.rs.txt` | example clips; scratch Rust test that dumps fbank, encoder output and tokens from a copy of this tree |
