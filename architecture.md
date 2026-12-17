# tinyasr architecture

How the Rust code turns 16 kHz audio into timed, punctuated words. Everything here is read from `src/` (the code is
ground truth). Model facts come from the files in `models/`, read with a small TZF dump script. Corrections from the
per-file review are folded in; section 12 lists the bugs and inconsistencies found along the way.

## 1. Big picture

```
16 kHz mono f32 audio
   │
   ├─► Silero VAD (vad.rs)              speech / silence per 512-sample chunk (hysteresis, per model)
   │
   ├─► Kaldi fbank (fbank.rs)           80 log-mel bins, 25 ms window, 10 ms hop (100 frames/s)
   │
   ├─► Encoder (model.rs | zapformer.rs)  conv subsampling ×2 → 50 frames/s; causal (streaming) or full context
   │        output: frames at 25 Hz (40 ms), width = enc_dim (512 in the shipped files)
   │
   ├─► Transducer (model.rs)            stateless decoder + joiner; RNN-T or TDT; greedy or beam search
   │        optional: end-of-turn (EOU) head, TDT duration head, LSTM hybrid decoder
   │
   ├─► Words (text.rs)                  tokens → words with times, per-language writing rules
   │
   └─► tinypar (tinypar.rs, optional)   paragraph / line breaks
```

Two entry points sit on top (`lib.rs`):

- **`Session`** (`session.rs`): live audio. A streaming pass gives text as the user speaks. The open sentence is
  re-decoded with full context at pauses. VAD, the EOU head and silence timers decide when a sentence is final.
- **`Transcription`** (`file.rs`): a finished recording. VAD runs lazily over the file, the file is cut into pieces at
  pauses (at most 20 s), and each piece gets a full-context decode.

All model files are passed in as bytes (`Files { asr, vad }`); the library does no I/O. `Models` is read-only and can
serve several sessions.

**Features.** The crate default is `std` (`Cargo.toml`: `default = ["std"]`). `no_std` is opt-in by turning the feature
off (`src/lib.rs:33`). `std` is used for thread pools, the session clock (`Instant`), environment variables
(`MAX_SYMBOLS`, `TINYASR_KERNEL`, …) and the buffer pool. Without `std`, the library needs no threads and no clock.
Other features: `c-api` (the C ABI in `src/ffi.rs` and `src/lid/ffi.rs`; off by default).

## 2. Model files

### 2.1 Recognizer: `.tzf` (TZF1 … TZF7)

`Tensors::parse` (`model.rs`) reads a little-endian container:

| Section | Content |
|---|---|
| magic | `TZF1`…`TZF7`; the version gates features (section 2.1 history below) |
| `cfg` | `u32` count, then `(u16 key, i32 value)` integer settings: `left_context`, `chunk`, `context`, `n_stacks`, `shared`, `lang_size`, `n_langs`, `arch`, … |
| `text` (TZF3+) | `(key, value)` string settings: language codes (`lang.K`), writing rules, `arch` (`"zapformer"`), VAD thresholds |
| tensors | name, dims, then `f32`, or integer codes with per-group scales (int8 or int4; scale f16 or f32) |
| `pieces` | the vocabulary: one string per token id; `▁` marks a word start |

Version history visible in the parser: TZF2 adds integer weights; TZF3 adds text settings and language codes; TZF4 adds
`lang_dec`; TZF5 adds `first_block_all`; TZF6 adds per-language units, sentence ends and trim marks; TZF7 adds VAD
thresholds and the Zapformer encoder (`arch`). An older library refuses a newer file.

`arch` is read from the text setting `"zapformer"` or the integer setting `arch = 1` (`model.rs`). Otherwise the
encoder is Zipformer2.

Every shape is checked at load (`Model::from_bytes`), so a corrupt or mismatched file is an error, not a later crash.
The widths and counts are read from the file, not fixed: the encoder output width is `enc_dim`, the decoder width is
`dec_dim`, and the number of languages is `n_langs`.

### 2.2 Two encoder families

| | Zipformer2 (icefall, causal) | Zapformer (`arch = 1`, causal) |
|---|---|---|
| Example files | `en-es-it-pt`, `zh`, `fr-de` (TZF3–6) | `ja`, `ko`, `fa`, `he`, `vi`, … (26 files, TZF7) |
| Stacks | `n_stacks` = 6; dims 192 / 256 / 384 / 512 / 384 / 256 (en-es-it-pt) | `n_stacks` = 4; dims e.g. 256 / 384 / 512 / 384 (ja) |
| Downsampling per stack | 1, 2, 4, 8, 4, 2 | 1, 2, 4, 2 (ja) |
| Output | last stack's full output, plus the extra channels of wider earlier stacks, then a learned 2-tap downsample → 512 at 25 Hz | `d0 · output_downsampling_factor` (2) → 512 at 25 Hz, then RMSNorm |
| Layer blocks | FF1 → nonlinear attention → self-attn-1 → conv-1 → FF2 → `bypass_mid` → self-attn-2 → conv-2 → FF3 → BiasNorm → bypass | RMSNorm inside attention only; FF1 → attention → conv → FF2 → causal sequence norm; residual scaled by 0.25, then clamped to [−5, 5] |
| Attention | multi-head, relative positions (`pos_dim`, 48 in the shipped files) | QK plus a relative-position basis (64 complex frequencies from triangular-window transforms, 128 real columns); value/gate projection; causal weighted mean |
| Conv module | depthwise conv per layer, kernel from `cnn_module_kernel.{s}` (15 or 31) | per stack, from `cnn_module_kernel.{s}` (31 in ja); kernel 0 removes the conv module and FF2 |

Both encoders share the `Linear` / `gemm` kernels, the fbank front end, and the transducer head below.
The Zipformer2 code is `src/model.rs` (`Stack`, `Layer`, `Conv`, `SelfAttn`, `NonlinAttn`); the Zapformer code is
`src/zapformer.rs`.

### 2.3 Other model files

- **`silero_vad.onnx`** (v5 or v6, 16 kHz branch): read by `onnx.rs`, run by `vad.rs`. The 16 kHz branch is picked by
  name: `16k/stft.forward_basis_buffer` present means v6; otherwise the v5 prefix is used. The v5 weights sit inside an
  ONNX `If` subgraph, which the reader walks. Tensor names share one flat namespace across subgraphs, and a duplicate
  name silently overwrites. The LID module also loads a copy for its own speech detection.
- **`models/tinypar.tpar.gz`** (`tinypar`, ~790 KB, int4-g64): paragraph and line-break model. Layout TPAR4: magic, a
  `u32` header length, a JSON header, then blobs in header order. In memory the embedding table stays int4 (288 KiB);
  the other weights are dequantized to f32 at load. Model: 8192 hashed character n-gram buckets, 223-dim input,
  4 layers at d = 160 with 4 heads and FFN 320, at most 64 sentences per call. Outputs: space, `\n`, `\n\n`.
  Header defaults: tau_pp 0.34 (raised to at least 0.50), tau_nl 0.45.
- **`models/tinylid.bin.gz`** (`lid/`): spoken language identification. Magic `TLID`, version 1. A Whisper-tiny-style
  encoder (4 layers, d = 384) with attention pooling and a final LayerNorm, then a linear head over 79 outputs (78
  languages plus `other`). Weights are 4-bit with an fp16 scale per group of 32 weights; the first conv uses a group of
  240 (one scale per output row). Weights are dequantized to f32 at load (~31 MB RAM). Its front end is a Whisper
  log-mel (80 mels, 400/160 STFT) computed inside `lid/mod.rs`, not `fbank.rs`. It uses its own GEMM
  (`src/lid/gemm.rs`), not `kernels::gemm`. Close-language groups come from the file; `DEFAULT_GROUPS` applies only to old
  files. `predict()` takes any audio up to 30 s and does no VAD. VAD is optional (`set_vad`) and is used only by
  `speech` / `speech_ranges`.

## 3. Front end

### 3.1 Audio and VAD (`vad.rs`)

- Input is 16 kHz mono; `SAMPLE_RATE` is 16 000. The code does not check the sample range.
- Silero VAD processes 512-sample chunks (32 ms). Each chunk is preceded by 64 samples of context and reflect-padded
  by 64 on the right, so the STFT sees 640 samples and produces 4 frames (256-sample window, hop 128).
- The STFT is a matrix product against a 258 × 256 basis read from the file (not a convolution op). Then four
  convolutions (strides 1, 2, 2, 1; channels 129→128→64→64→128) with ReLU, an LSTM cell (128 units), ReLU, a linear
  layer and sigmoid.
- Speech starts above `vad_on` and ends at or below `vad_off`: `voiced = p > vad_on || (was_voiced && p > vad_off)`.
  Defaults are 0.5 / 0.35. Per-model settings (TZF7) override them. If only `vad_on` is set, `vad_off = 0.7 × vad_on`;
  `vad_off > vad_on` is rejected.

### 3.2 Features (`fbank.rs`)

Kaldi / kaldi-native-fbank defaults, as sherpa-onnx uses them for Zipformer. In `Fbank::frame`, per 25 ms frame:

1. Extract 400 samples centred on sample `160·i + 80`; samples outside the signal are mirrored.
2. Subtract the frame mean (DC removal).
3. Pre-emphasis, a first-order FIR: `y[j] = x[j] − 0.97·x[j−1]`; the first sample uses `x[0]` for `x[−1]`. This is
   the only waveform-level filter in the pipeline.
4. Povey window: `(0.5 − 0.5·cos(2πn/399))^0.85`.
5. 512-point FFT (zero-padded), power spectrum for bins 0–255.
6. 80 triangular mel filters from 20 Hz to 7600 Hz, mel = `1127·ln(1 + f/700)`; the filters are not area-normalised.
7. Natural log of each mel energy, floored at `f32::EPSILON`.

No dither, no CMVN, no gain, and no per-utterance normalisation: any scaling is learned by the network's first layers.
Streaming: `Fbank::num_ready` gives the frames whose window is complete. After `finish`, `Fbank::num_frames` emits the
tail frames with mirrored end samples. Batch paths are `Fbank::frames` (file mode, `model.rs`) and `frames_at` (stream).

### 3.3 Convolutional subsampling (front end)

Both encoders start the same way: 80 × t features → three 3×3 convolutions → a ConvNeXt block → a linear layer to the
first stack's width.

| | Zipformer2 `Embed` | Zapformer `ZapEmbed` |
|---|---|---|
| conv 1 | 1 → 8, 3×3 | 1 → 16, 3×3, stride (1,1) |
| conv 2 | 8 → 32, 3×3, stride 2 | 16 → 64, 3×3, stride 2 |
| conv 3 | 32 → 128, 3×3, stride (1, 2) | 64 → 128, 3×3, stride (1, 2) |
| activation | swoosh-R | swash |
| ConvNeXt | depthwise 7×7 (128), pointwise 128 → 384 → 128, residual | same, with symmetric (3,3) padding |
| output | `out` (19 × 128 → d0), then BiasNorm | `out` (19 × 128 → d0), then output scaled by 0.15 (no norm) |

The output is 50 frames/s (fbank 100/s, subsampled ×2). The 19-bin frequency axis after the convolutions is fixed (`FW`).

The **language vector** (`lang_embed`, one row per language, d0 wide) is added to every encoder input frame.

## 4. Encoder

### 4.1 Full-context and streaming

- **Full context** (`Model::encode_full`, `Model::full_head`, `Model::encode_audio`): the whole segment, no attention mask;
  each depthwise convolution sees the whole segment. Used for the second pass (re-decodes and file mode).
- **Streaming** (`Stream`, `Model::encode` with state): input arrives in chunks, and each layer keeps state.
  - Zipformer2: left context of `left_context` 50 Hz frames (128 in every shipped file), divided by each stack's
    downsampling factor. Cached: attention keys, the value tensors of the left context, the nonlinear-attention input,
    and the convolution tails (`LayerState`).
  - Zapformer: a sliding window of fbank features, re-encoded causally at each step (`Stream::chunk`, `zap_feats`). The
    window is capped at `2 · (left_context + chunk) + 16` fbank frames.

**Chunk arithmetic** (`Stream::window`, `Stream::accept`, `Stream::chunk`), with `c` = the model's `chunk` setting:

| Quantity | Value (code) | Duration |
|---|---|---|
| fbank frames consumed per step | `2c` | `2c` × 10 ms |
| fbank window fed to the encoder (`window`) | `2c + 13` | the last 13 frames overlap the next window |
| 50 Hz frames the encoder gets per step (`t`) | `tc − 3` = `c` (`tc` = `c + 3` after the convolutions) | `c` × 20 ms |
| output frames per step (25 Hz; `frame0 = chunks · t / 2`) | `c / 2` | `c` × 20 ms |

A step adds `c × 20 ms` of audio. `c = 16` (31 of the 38 `.tzf` files) gives 320 ms steps; `c = 32` (`ar`, `zh`,
`fr-de`, `id-ms`, `tr-az`, `hi-mr-ur`, `pl-cs-sk`) gives 640 ms steps. The first step waits until `2c + 13` fbank frames
exist; then one step per `2c` new frames.

Left-context slots that hold no audio yet are marked `masked` (`Stream::chunk`: `j + processed < left`), so they do not
take part in attention. Zapformer's causal sums (the CausalSeqNorm and the weighted means) restart at the start of each
encode window, so the streamed output depends on where the window starts. Whether that is intended is open (section 12).

### 4.2 Zipformer2 internals (`model.rs`)

- `Layer::forward` runs, in order: FF1 → nonlinear attention (gated) → self-attn-1 → conv-1 → FF2 → `bypass_mid` →
  self-attn-2 → conv-2 → FF3 → BiasNorm → bypass against the layer input. The attention keys, value caches,
  nonlinear-attention input and convolution tails are the streaming state.
- `Stack::forward`: with `ds > 1`, the input is downsampled by a softmax-weighted sum of `ds` consecutive frames
  (`downsample`), run through the layers, and upsampled back with a learned bypass (`combine`).
- Activations are the swoosh family (`swoosh_l`, `swoosh_r`).
- `Model::encode` joins stacks of different width by truncating or zero-padding to the next stack's width
  (`convert_num_channels`). The final 25 Hz output is the last stack's full output, plus the channels
  `od..d` of each earlier stack that is wider than the running width, then the 2-tap downsample (`encoder.downsample_output`).

### 4.3 Zapformer internals (`zapformer.rs`)

- Input is padded to a multiple of the largest downsampling factor by repeating the last frame. Padded frames are not
  masked, and in full-context mode attention is unmasked.
- Each stack: `proj` maps `d0 · ds` down to the stack dimension, and `proj_t` maps back up. `proj_t` is the transpose of
  `proj`, not a separate tensor. `input_scale` scales the stack input. `residual_scales` (nl + 1 per stack) are used only
  in the bypass sum; the layers have none.
- Layer block order: FF1 → attention → conv (if the stack's kernel is non-zero) → FF2 (same condition) → causal sequence
  norm. Q, K and the relative-position read use the pre-FF1 input; V and the gates read the post-FF1 input. The layer
  output is `src + 0.25 · delta`, then CausalSeqNorm and a clamp to [−5, 5].
- The relative-position basis is 64 complex frequencies (triangular-window transforms over lags −(t−1)…(t−1)), stored as
  128 real columns per row (`zapformer.rs:274-321`).
- Streaming (`ZapEncoder::encode`): the chunk size is in 50 Hz frames; left context is `left_frames / chunk_size` chunks.
  The output keeps the last `chunk / 2` frames.

## 5. Transducer: decoder, joiner, search

### 5.1 Stateless decoder (`Model::decoder_y`)

- Input: the last `context` tokens. `context` is a setting (1–16); the shipped Zipformer2 files use 2 and the Zapformer
  files use 6. The blank token 0 is the start.
- Each token is embedded (`decoder.embedding`): kept as int8 only when the file has one scale per row (`Ints::per_row`);
  otherwise f32. The width `dec_dim` is read from the file (512 in the shipped files).
- A causal convolution over the `context` embeddings (`decoder.conv`, groups of 4 channels). With `dec_conv2_k` set
  (e.g. 4 in Zapformer `ja`), a second gated convolution block follows: depthwise conv, two linear maps, a learned gate
  (`decoder.conv2_gate.g`).
- Optional **LSTM hybrid** (`decoder.lstm`, e.g. `zh`): an LSTM over the whole token history, added to the stateless
  output through a learned scalar gate (`lstm_gate_m`). One LSTM step per emitted token; state is kept in `Decoding`.
- Optional **per-language decoder bias** (`lang_dec`, TZF4+): added to the decoder output, so the language reaches the
  joiner at every step.

### 5.2 Joiner and per-language output blocks (`Model::from_bytes`, `Joiner`)

- `joiner.encoder_proj` (enc_dim → joiner dim), `joiner.decoder_proj` (dec_dim → joiner dim).
- The joint is `tanh(enc_proj[t] + dec_proj(decoder_out))`, then `joiner.output_linear` to the vocabulary.
- The vocabulary is split into blocks: `shared` tokens, then one block of `lang_size` tokens per language. A language can
  emit the shared block, English's block (block 0, unless `first_block_all = 0`), and its own block. Pieces containing
  letters that belong to another language's `own` set are removed, so for example a Ukrainian `ґ` is produced only by
  Ukrainian.
- Each language has its own output `Linear` over its allowed ids (`Joiner::out[lang]`); id 0 (blank) is always the first
  output.

Vocabulary sizes from the files: `en-es-it-pt` 4128 (shared 32, lang_size 1024, 4 languages); `zh` 14368 (shared 32,
lang_size 7168, 2 languages); `ja` 4128 (shared 4128, 3 languages, no per-language blocks).

### 5.3 Search (`Model::greedy`, `beam_rnnt`, `beam_tdt`, `greedy_tdt`)

- **RNN-T** (blank id 0): one output per encoder frame. A non-blank token advances the decoder and stays on the frame; a
  blank moves on. The search dispatches to the TDT path whenever the file has a duration head.
- **TDT** (`joiner.duration_linear`): the joiner also predicts how many frames a token spans, so one step can jump several
  frames. The number of durations is defined by the file (at least 2; 5 in `zh` and `ja`). Zero-duration tokens on one
  frame are capped at `TDT_MAX_SYM` = 5 rounds, then forced on by one frame.
- **Greedy tokens per frame**: `MAX_SYMBOLS` (environment variable, std builds only), default 3.
- **Greedy** is used for streaming text. **Beam search** (default `DEFAULT_BEAM` = 4) is used for the full-context pass;
  hypotheses with the same text are merged (log-add). A hypothesis clones its decoder state; `IhCache` keeps LSTM input
  rows (64 entries).
- Output: `Token { id, frame, logp }`; the frame is the 25 Hz output frame (40 ms).

### 5.4 End-of-turn (EOU) head (`Head`, `eou_head.*`)

Present in the `en-es-it-pt`-style files (v5.6 on); without it a sentence ends only after 1.6 s of silence.

- Takes the last `HEAD_K` = 50 encoder frames (2 s at 25 Hz), right-aligned, and the decoder output.
- Encoder frames → linear → GELU → add a learned position vector → attention pooling (one score per frame, softmax). The
  pooled vector is concatenated with the last frame. The decoder output → linear → GELU; both are concatenated → linear
  → GELU → linear → sigmoid.
- Output: P(the speaker has finished). `Model::head_on` runs greedy decoding and then decodes the tokens with id 12 (EOU)
  removed. Token 12 is the EOU marker, not text (`text.rs::EOU_TOKEN`).

## 6. From tokens to words (`text.rs`)

- Word starts: a piece that begins with `▁` starts a new word. A piece without `▁` joins the previous word, including
  word-internal subword pieces. A first piece without `▁` also starts a word. Token id 12 (EOU) is skipped; empty words
  are dropped.
- Times: `frame × 0.04` s, plus the window start that the caller passes (`session.rs` passes the stream window start;
  `file.rs` maps frames to absolute frames and passes 0). Each word keeps the times of its first and last token. `tw` is
  the time of its last letter or digit, falling back to the first token's time if there is none.
- Word spans (`spans`): a word starts at its first emission minus `LAG` (0.32 s), floored at the previous word's end; it
  ends at its last emission minus `LAG`, plus one frame. Words at most 3 frames apart are merged. `heard_until` limits the
  end to the audio already heard.
- `Units` (per language, from the file): `Word` (spaces between words); `Char` (one timed unit per character, but only
  for wide letters, such as Chinese characters and Hangul; Latin letters and digits stay one unit, and punctuation sticks
  to the unit before it); `Khmer` (syllables, with bare-consonant merging and a subscript exception).
- Sentence ends (`is_end`): `. ? !`, `… ។ ؟`, and the language's own `ends` marks. A trailing `"` or `»` is ignored for
  this test.
- Quotes: when the language sets `quotes`, `«»` are shown as that pair (Khmer shows `“ ”`); otherwise they are shown as
  written. `balance_quotes` decides direction by position, then drops unmatched marks.
- Punctuation: a full stop is added when the model wrote none (`full_stop`); `trim` marks are dropped before it. `cap`
  capitalises the first letter of a sentence (`session.rs`, `file.rs`).
- `Word::join` marks words written without a space before them (Chinese characters, Khmer syllables).
- The sentence-closing helper `close` lives in `session.rs`, not `text.rs`.

## 7. Live recognition: `Session` (`session.rs`)

Streaming runs over all audio in steps of `chunk` × 20 ms (section 4.1). The text is split into three regions:

1. **Frozen** sentences: final, never changed (`Event::Commit`).
2. **Open** region (after the last frozen sentence): re-decoded with full context at every short pause and at least every
   0.32 s of new audio, with left context before it (0, 1 s or 4 s, depending on how the previous piece ended; `CTX` is
   the maximum kept). Its words replace the previous partial (`Event::Partial`).
3. **Tail**: the streaming pass's newest, least sure words.

A pause is 0.32 s of quiet. The end-of-turn head is read at 0.24 s of silence; if it says "not finished", it is read again
at 0.48 s. The sentence is frozen at 0.48 s of silence, so the re-decode hears the word's end.

A sentence is closed when:

- (a) the EOU head says the speaker has finished, or
- (b) 3 s of silence pass **with the head**; without the head, the cut is at 1.6 s of silence;
- (c) the re-decode writes `. ? !` and the next sentence has started, with at least 1.5 s of audio heard after that end and
  the previous re-decode writing the same end.

`finish` freezes everything. With `tinypar` loaded, `finish` emits one `Event::Replace` only when there are at least two
committed pieces and at least 300 characters (`MIN_PARA_CHARS`). Otherwise no `Replace` is emitted.

**Timing and fallbacks.** Re-decodes are spaced by how long they took, to keep them under about a third of real time. If
the streaming pass takes more than 55% of real time over at least 1 s, it is dropped for the rest of the session
(`skip_stream`); then the re-decode gap becomes 1.5× instead of 2×. A re-decode above 0.45 real time also triggers the
1.5× gap. Without `Options::clock`, std builds time re-decodes with `Instant`; the `decode_rtf` × audio estimate is only
the fallback when no time source exists.

**`low_cpu`:** runs the EOU head once per pause on a 10 s window (not a 0.24 s read); mid-sentence refreshes are greedy
(beam 1); the re-decode spacing is about a quarter of real time instead of a third.

**Display and diagnostics.** An unfinished pause is shown as `...` but never committed. `Event::Eou` reports the head's
probability at a pause, for diagnostics.

**Several languages** (`Session::new(&models, &["en", "ru"], …)`): every full-context re-decode runs in each allowed
language, and the transcript with the highest mean token log-probability is kept (`Event::Language` reports a switch).
This costs one full pass per language. With one language there is no extra cost.

## 8. Finished recordings: `Transcription` (`file.rs`)

1. **Lazy VAD.** Speech flags are computed as pieces need them, 10 s at a time (`heard_to`, `speech_from`), with the same
   flags as one pass over the whole file.
2. **Cutting.** A piece runs from the end of the last one to the end of the sentence: a pause where the EOU head says the
   speaker has finished (asked 0.24 s into each pause, as live), or 3 s of silence, and never beyond 20 s. Without a head,
   pieces end only at 3 s of silence or the cap.
3. **Decoding.** With one language, a head, and no left context, the encoder output is shared between the head check and
   the piece's decode. Otherwise, at each pause with a head, `Model::eou` runs an encode plus greedy decode over up to 30 s
   of turn, and the piece is encoded and decoded again. With several languages, `Models::full` runs a full pass per
   language and keeps the one with the highest mean log-probability (`lib.rs`). Note: the shared path has no 30 s cap (section 12).
4. **Left context.** A piece cut short gets 1 s of left context after a sentence-end cut, and 4 s after a pause cut.
5. **Words** are yielded piece by piece as an iterator.
6. **Paragraphs.** With `tinypar` loaded, each piece is formatted with `ParaState::format_piece`, with up to 4 pieces of
   lookahead. This runs outside `with_threads`, so the tinypar matrix products are single-threaded in file mode.

## 9. Integer kernels and memory (`kernels.rs`, `pool.rs`)

- **Integer weights** (`Quant`): codes are stored as two's-complement int4 nibbles (two per byte), or as int8. Each
  group of weights in a row has one scale. Groups must be a multiple of 16 (`Quant` asserts this). Int4 scales are divided
  by 16 at pack time; the kernels multiply the codes back by 16 (exact in int8). The shipped groups are 512, 384, 64 and 240
  (`lid` conv1); the decoder embedding is one scale per row.
- **Activations** are quantized per call to int8 per row and per group (`pack_act`); int32 sums are scaled into f32 at each
  group end.
- **`QuantF`**: a variant that multiplies integer codes in f32, used by the joiner and the front end.
- **`Weight`**: three variants (f32 packed, int8 `Quant`, `QuantF`), chosen per tensor at load.
- **`gemm_wide`**: on aarch64 and ARMv7 with k a multiple of 16, 16-bit activations are split into high and low int8 rows
  (2× the work) for accuracy.
- **Kernel choice** is made once, per CPU:
  - aarch64: `i8mm` (`smmla`) when the CPU has both `i8mm` and `dotprod`; `sdot` for dotprod alone; plain NEON otherwise.
    `INT8_DOT=0` selects the f32 path.
  - ARMv7 (Linux/Android): inline-asm NEON kernels; the default is plain NEON (no `sdot`).
  - x86-64: the integer kernel is the default when AVX is present (AVX, AVX2, AVX-VNNI, AVX-512 VNNI, chosen at run time);
    f32 only without AVX. `TINYASR_INT8=0` selects f32; `TINYASR_INT8=1` selects the scalar kernel without AVX.
    `TINYASR_X86` caps the SIMD level; `TINYASR_INT_X86` disables AVX-512 VNNI (any value) or AVX-VNNI (`avx2`).
  - wasm: SIMD128 is chosen at compile time (cfg), not at run time.
  - `TINYASR_KERNEL=f32|scalar|neon|dot` forces a kernel on aarch64 (std builds). It is read only there, and only the
    listed values are recognised (`i8mm` is not).
- **Float kernels**: explicit NEON on aarch64 and ARMv7 (asm), explicit AVX and AVX-512 on x86-64, and LLVM-vectorized
  code elsewhere. `exp` and `ln` are branch-free polynomials (`exp` has about 2e-7 relative error; `ln` is used on a
  restricted range).
- **Buffer pool** (`pool.rs`, std only): `zeros`, `copy`, `any` (for buffers that are fully overwritten) and `give`. Buffers
  under 4096 f32 values (16 KiB) are never pooled. The pool keeps at most 3 << 20 f32 values (12 MiB), and a kept buffer is
  reused only if its capacity is between n and 2n. The pool is cleared when the outermost call returns
  (`Models::with_threads`). Without `std`, `take` returns nothing and `give` drops the buffer.

## 10. Threads and determinism (`par.rs`, `lib.rs`)

- One thread by default. `Models::set_threads(n)` creates the pool; OS worker threads start on the first parallel run.
  `Models::set_parallel_for(threads, f)` hands the work to the host's own parallel-for instead.
- Steps split across threads: the convolutions, the ConvNeXt block, the attention and the matrix products; the fbank
  frames (`fbank.rs`); the Zapformer per-head loop; the LID attention heads; and the kernels' pair path. Steps too small to
  be worth splitting (`par::MIN_WORK`) stay on one thread.
- A nested step inside a task runs serially. A second concurrent step on the same executor runs serially on its own thread.
- `serial_dec` runs the decoder search through `par::serial` (`model.rs`, `lib.rs`).
- The LID model has its own thread API (`set_threads`, `set_parallel_for`, `predict_parallel`) on the same pool. A second
  concurrent prediction runs unsplit on the calling thread.
- Each output value is computed by the same code whichever thread runs it, so results are the same for any thread count.

## 11. Where to look

| Topic | File | Key items |
|---|---|---|
| Public API, options, events | `src/lib.rs` | `Models`, `Files`, `Session`, `Options`, `Event`, `Word` |
| Live session | `src/session.rs` | `Session::push`, `redecode`, `freeze`, `commit`, `end_sentence`, `close` |
| File transcription | `src/file.rs` | `Transcription::new`, piece cutting, lazy VAD |
| Zipformer2 weights, layers, streaming state | `src/model.rs` | `Model::from_bytes`, `Layer`, `Stack`, `Stream`, `Joiner`, `Head` |
| Zapformer encoder | `src/zapformer.rs` | `ZapEncoder::load`, `ZapEncoder::encode`, `ZapEmbed` |
| Search | `src/model.rs` | `greedy`, `beam_rnnt`, `beam_tdt`, `greedy_tdt`, `search`, `head_on` |
| Words and punctuation | `src/text.rs` | `words`, `units`, `spans`, `is_end`, `show_quotes`, `balance_quotes`, `cap` |
| Front end | `src/fbank.rs`, `src/vad.rs` | `Fbank::frame`, `Vad::from_onnx`, `Vad::chunk` |
| ONNX reader (for the VAD weights) | `src/onnx.rs` | `Graph::parse`, `Graph::tensor` |
| Tensor file | `src/model.rs` | `Tensors::parse` |
| Integer / float kernels | `src/kernels.rs` | `Quant`, `QuantF`, `Weight`, `Packed`, `gemm`, `Linear` |
| Paragraphs | `src/tinypar.rs` | `TinyPar`, `ParaState` |
| Language ID | `src/lid/mod.rs`, `src/lid/gemm.rs` | `lid::Model::predict`, `speech`, `set_vad`, `restrict`, `predict_resampled` |
| C API (recognizer) | `src/ffi.rs`, `include/tinyasr.h` | JSON results; compiled with `c-api` |
| C API (language ID) | `src/lid/ffi.rs`, `include/tinylid.h` | float probabilities, log-mel, speech samples |
| WebAssembly binding | `web/wasm/src/lib.rs`, `web/build.sh` | `tinyasr_alloc`, `tinyasr_clock`, threads (`tinyasr-mt.wasm`) |
| Threads | `src/par.rs` | `Pool`, `chunks_mut`, `map`, `serial` |
| Buffers | `src/pool.rs` | `zeros`, `copy`, `any`, `give`, `clear` |
| no_std runtime | `src/no_std_runtime.rs`, `src/compat.rs` | allocator, panic handler, libm shims |

## 12. Known issues and open questions

Found while reviewing the code (not yet fixed; no code was changed in this pass):

Fixed in commit `deeb23e`:

- **Malformed LID model could panic.** `d = 0` and `d = 2` (the sinusoid `half - 1`), FFN width 0 and `n_langs = 0` are
  now rejected at load. Tests cover them.
- **Header version mismatch.** `include/tinyasr.h` now says 9, matching `tinyasr_version()`.
- **Zapformer divisibility.** `ZapEncoder::load` now requires every stack's `ds` to divide `ds_max`.
- **Zapformer short input.** `encode` returns empty for `t < 9`; `t = 7` or `8` underflowed in `conv3_swash`.
- **Test data path.** The `tinypar` tests read `TINYPAR_TEST_MODEL` or `models/tinypar.tpar`, and skip when the file is
  missing. The shipped model is gzipped; gunzip it first to run those tests.
- **Stale comment references.** The `session.rs` module doc now points to `web/index.html`, and `zapformer.rs` no longer
  mentions `par::for_each`.

Still open (behaviour decisions, not changed):

- **Zapformer streaming depends on the window start.** `CausalSeqNorm` restarts its running sums at the first row of each
  encode call, and streaming re-encodes a trimmed window (`model.rs`, `max_f = 2*(left+chunk)+16`). The ballast prior
  damps the effect. It is a bug only if streamed and full-context outputs must match; that has not been checked against a
  model.
- **File-mode shared path has no 30 s cap.** With one language and a head, `file.rs` feeds `compress(audio[open0..b])` to
  `encode_audio` with no limit. The separate path caps at 750 frames (30 s). A piece is at most about 20 s of speech plus
  leading silence and pauses, so the practical risk is small.
- **Unverified claims in comments.** Some timing and accuracy figures in `lid/mod.rs`, `par.rs` (task-handout and wake-up
  costs) and `kernels.rs` (QuantF speedups, ln error) could not be checked from the repo.
- **Tinypar file location.** The `.tpar` is shipped gzipped (`models/tinypar.tpar.gz`); the review agent looked only for the
  uncompressed file.
- **Pause features in tinypar.** Both shipped callers pass no pauses, so tinypar's pause features (scalars 13–14) are always
  zero. Whether the model was trained with them is not visible from the code.
