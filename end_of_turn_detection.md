# End-of-turn detection for tinyasr: how it works today and how to add it to models without it

Written for the `tinyasr-docs` worktree. Everything marked **measured** was run on this machine (Ryzen 5 5600G, 6 cores) with the
`fr-de` model; everything marked **not tested** was not. Scripts are in `onnx_poc/eou_poc/` (listed at the end). No Rust code was changed.

## 1. Short answers

1. **Streaming STT with the Rust implementation: yes, it already exists** (`Session`, `src/session.rs`; C API `tinyasr_session_new / push / finish`). It
   runs the causal encoder in 640 ms steps for `fr-de` (320 ms for 31 of the 38 files), shows partial text while the speaker talks and freezes
   whole sentences with `Commit` events. Measured on 90 turns, real-time feed in 100 ms chunks: first word on screen a median 0.53 s after speech
   starts, streamed WER 2.3-2.5 % (the file mode gets 2.28 % on the full eval set), about 0.2 of one core in total.
2. **`fr-de` has no end-of-turn (EOU) head, so a sentence is only frozen 1.6 s after the speaker stops** (measured: median 1.81-1.82 s after the
   end of speech; 2.4-2.5 s for a sentence inside a longer turn). The text itself is on screen almost at once (the final text first appears a median
   0.1 s before the speech ends); only its *finality* is late. That delay is what an EOU detector removes.
3. **Only 2 of the 38 shipped models have a head** (`en-es-it-pt`, `en-ru-uk`), found by listing the tensors of every file. The head is tiny
   (250 082 parameters, 11 tensors) and sits on the frozen encoder, so it can be added to any other model **without touching Rust code**: train it, write
   the 11 `eou_head.*` tensors into the `.tzf` and `Head::load` picks them up by name.
4. **Proof of concept (measured):** a head trained on frozen `fr-de` features reaches AUROC 0.996 on unseen turns of the training voice and 0.985 / 0.984
   on two voices it never saw. Written into a copy of `fr-de.tzf`, the unmodified Rust `Session` accepted it and froze sentences a median **0.66 s**
   after the end of speech instead of 1.82 s, with unchanged WER. The price: on turns with an inserted 0.6 s pause **inside** a sentence, 6 of 90
   turns got an extra cut (6.7 %). All of this is TTS speech; it shows feasibility, not production quality (section 6).

## 2. How the Rust implementation decides today

`Session` runs Silero VAD on 40 ms frames (`FR` = 640 samples) and counts the silent frames after speech (`quiet`, `q` in `session.rs` around line 540):

| Condition | With head | Without head (`fr-de`) |
|---|---|---|
| `q == 6` (0.24 s of silence) | run the head over the turn so far; P > 0.5: remember "finished" | nothing |
| `q == 12` (0.48 s) | ask again if the first answer was "not finished"; if finished: `end_sentence()` (freeze) | nothing |
| `q == 75` (3.0 s) | `end_sentence()` anyway | - |
| `q == 40` (1.6 s) | - | `end_sentence()` |
| punctuation rule (c) | the re-decode writes `. ? !` and a new sentence has started, at least 1.5 s of audio after that end, same end in the previous re-decode | same |

`end_sentence` freezes the open region as a `Commit` event. The numbers 6, 12, 40, 75 and P > 0.5 are constants in the code, not options.

**What the head computes** (`Model::head_on`, `Head::prob` in `model.rs`; the `en-es-it-pt` tensors have exactly these shapes):

- Input 1: the last `HEAD_K = 50` frames (2 s at 25 Hz, right-aligned) of the **full-context** encoder output over the turn so far (audio since the
  last sentence end, including the pause; at most 30 s, 10 s in `low_cpu`).
- Input 2: the decoder output (before the joiner projection) after greedily decoding that audio: the stateless conv output plus the gated LSTM output
  after `[blank] + decoded tokens`.
- `e.0` Linear 512 -> 192, GELU, add the learned position vector `pos` (50 x 192); `att` Linear 192 -> 1, softmax over the valid frames, weighted sum;
  concatenate the pooled vector and the last frame (384); `d.0` Linear 512 -> 96, GELU on the decoder output; concatenate (480); `out.0` Linear 480 -> 192,
  GELU; `out.2` Linear 192 -> 1; sigmoid. P(the speaker has finished). The comment in `session.rs` says it was trained on 0-0.5 s of silence after speech.
- Cost: one extra full-context encoder pass over the turn at `q == 6` (and again at `q == 12` after a "no"); the encoder runs at RTF about 0.03.

**Side observation, not resolved:** `text.rs::EOU_TOKEN = 12` is dropped from every transcript, but piece 12 of the vocabulary is the straight double quote `"`
in all 38 files. Either the label is wrong in the export or straight quotes are silently dropped from the output. Worth a look before relying on token 12 for anything.

## 3. Measured streaming behaviour of `fr-de` without a head

`runner_stream.c` feeds raw 16 kHz files to a `Session` in 100 ms chunks **at wall-clock speed** and then 3 s of digital silence, and logs every event with the
time it arrived. `stream_analyze.py` compares that with the audio (speech end = last 20 ms frame above 2 % of the peak). Test turns are the lynx_phoneme
evaluation turns (TTS, one or two sentences each).

| Measurement (no head, 90 random turns) | Result |
|---|---|
| Time from speech start to the first partial that shows a word | median 0.53 s (p10 0.42, p90 0.88) |
| Partial events per turn | median 12 |
| Final commit minus end of speech | median 1.81 s (p10 1.57, p90 1.88) |
| A sentence inside a turn: commit minus its last word | median 2.42 s (p10 2.25, p90 2.87) |
| Final text first on screen (partials) minus end of speech | median -0.08 s (the text is there before the speech ends) |
| Commits against sentences in the reference | 155 for 161; 82 of 90 turns had exactly the right number |
| WER of the committed text | 2.32 % (1 036 words) |
| CPU | 19.4 s user time for 83 s of stream (8 turns plus the silences) = 0.23 core |

So the remaining problem is only the 1.6-2.5 s before a sentence becomes final (a voice assistant would wait that long before answering).

## 4. Options for adding end-of-turn detection

| # | Option | Gain | Cost / risk | Verdict |
|---|---|---|---|---|
| A | Make the no-head timeout configurable (constant `40`) and lower it, e.g. to 0.8 s | up to 0.8 s | any pause longer than the timeout cuts the sentence; no model information used | quick stopgap, small Rust change |
| B | Punctuation rule: freeze when the text ends in `. ? !` and there is silence | would be early | **measured:** the greedy transcript ends in `. ? !` on 32-40 % of the mid-sentence cuts, because the model writes a full stop wherever the audio stops | not usable alone |
| C | **Train an EOU head on the frozen encoder (as in the 2 shipped models)** | 1.1-1.2 s (measured) | training data with turn labels; calibrate the false-cut rate on real speech | **recommended**, section 5 |
| D | Let the transducer emit an EOU token | can fire before the silence even starts | needs a TDT fine-tune of the whole model (loss, training loop, data); the vocabulary slot 12 is a quote in these files | only after C, if more speed is needed |
| E | Semantic turn detector on the partial text (small LM or the dialogue LLM itself) | catches "sentence complete but speaker continues" | extra model, extra latency; complements C | optional later |

D is what streaming "EOU" models usually do; here it is much more work than C because it changes the transducer itself, while C leaves the 62 M model
untouched and adds 1 MB.

## 5. Recommended implementation (option C)

### 5.1 What is needed

1. **Frozen features.** The `fr-de` encoder, decoder and joiner already exist outside Rust (`convert_to_onnx.md`, `onnx_poc/`): PyTorch / ONNX encoder, numpy fbank
   that matches the Rust one, the greedy TDT loop and the decoder output before the joiner (`eou_poc/features.py`). For each training sample compute the last 50
   encoder frames, the valid count and the 512-d decoder vector, exactly what `head_on` feeds the head.
2. **Samples and labels.** One sample = the turn-so-far audio up to a cut point + 0.24-0.5 s of silence. Label 1 if the cut is a **sentence end** (the session
   should freeze), 0 if it is a **word boundary inside a sentence** (the speaker goes on). Trailing silence is trimmed first and re-added with the same random
   length for every class, so the length of the silence is not a cue. Context starts at the first word of the sentence (the session's `turn0`).
3. **Head and training.** The same 250 082-parameter module as `Head` (`train_head.py`: BCE, AdamW lr 1e-3, weight decay 1e-2, batch 64, 40 epochs, a few seconds on CPU).
4. **Write it into the model.** `add_head.py` inserts the 11 tensors `eou_head.{e.0.weight, e.0.bias, pos, att.weight, att.bias, d.0.weight, d.0.bias, out.0.weight, out.0.bias,
   out.2.weight, out.2.bias}` as float32 (1 MB) before the vocabulary and bumps the tensor count. The rest of the file is byte-identical. `Head::load` accepts f32 or int
   tensors, so no quantisation step is needed. The Python reader parses the result and the Rust library loaded it and emitted `eou` events (measured).
5. **Evaluate with the real `Session`**, not only offline: `runner_stream.c` + `stream_analyze.py` (latency, extra cuts, WER, CPU).

### 5.2 What the proof of concept did (measured)

- **Data:** 3 484 samples from 950 lynx_phoneme turns; word times and sentence ends from tinyasr's own full-file transcript. Train: 500 turns of the clone voice
  (1 866 samples, half positive). Validation: clone `test_unseen` (534), held-out female voice nf10 (534), held-out male voice nm06 (550); the two voices were never used
  for anything else.
- **Offline result** (threshold 0.5; the punctuation baseline is option B on the same samples):

| Set | AUROC | Accuracy | True-positive rate | False-positive rate | Punctuation baseline: FPR |
|---|---|---|---|---|---|
| train | 1.000 | 99.6 % | 100.0 % | 0.9 % | 34.8 % |
| clone, unseen sentences | 0.996 | 96.6 % | 99.3 % | 6.0 % | 31.8 % |
| held-out female voice | 0.985 | 96.3 % | 98.9 % | 6.4 % | 36.7 % |
| held-out male voice | 0.984 | 94.7 % | 99.6 % | 10.2 % | 40.4 % |

- **Online result** (real `Session`, 100 ms chunks at real-time speed, 3 s of silence after each turn; 30 turns from each of three sets that were not used for training or
  validation, two sentences per turn on average; "inner" = a sentence that is followed by another one in the same turn):

| | No head | With the trained head |
|---|---|---|
| Final commit minus end of speech (median / p90) | 1.82 s / 1.89 s | **0.66 s / 0.73 s** |
| Inner commit minus the sentence's last word (median / p90) | 2.48 s / 2.95 s | **0.65 s / 2.38 s** |
| WER of the committed text | 2.48 % | 2.24 % |
| Commits for 181 reference sentences | 180 | 179 |
| EOU events with P > 0.5 | - | 185 of 197 |
| CPU (8 turns, 83 s of stream) | 19.4 s | 16.5 s (sentences end earlier, fewer silent re-decodes) |

  The p90 of the inner commit stays high because on some sentence boundaries the head said "not finished" and the old rule (c) closed the sentence about 2.4 s later.
- **Stress test for false cuts:** the same 90 turns with a 0.6 s silence inserted at a word boundary inside the first sentence:

| | No head | With the trained head |
|---|---|---|
| Commits for 181 reference sentences | 179 | 185 |
| Turns with commits == sentences | 85 of 90 | 79 of 90 |
| Final commit minus end of speech | 1.82 s | 0.67 s |
| WER | 2.90 % | 2.57 % |

  The head cut a sentence in two in about **6 of 90 turns (6.7 %)** more than the no-head model, in line with the 6-10 % false-positive rate offline. It does not hurt WER here because both
  halves are still transcribed; for a voice assistant it would mean answering half a sentence.

### 5.3 What is still open before this is usable (not done)

- **Real data.** Everything above is clean TTS speech with digital silence. Conversational speech has hesitations ("ähm"), lengthened words, trailing-off sentences, breathing, room and
  telephone noise. The head needs training and test data with real turn ends: either annotated conversations or the product's own call logs with the end of turn marked by what the user
  did next. Without that the 6.7 % false-cut rate and the 0.66 s are only indicative.
- **The use case's channel.** lynx_chat runs at 8 kHz telephone quality. The encoder was trained on 16 kHz speech; train and test the head on band-limited / codec-degraded audio.
- **Threshold and trade-off.** The Rust code hard-codes P > 0.5 at 0.24 s and 0.48 s. Choose the operating point from the false-cut cost: a higher threshold (0.8) or only the 0.48 s read
  trades 0.2 s of latency for fewer cuts. Make it an option (small Rust change) instead of a constant.
- **More hard negatives.** Add samples that end mid-sentence on a *complete-looking* clause ("Ich möchte ... " / "und dann ..."), lengthened last syllables and filled pauses; add the
  sentence-final-but-the-speaker-continues case as its own evaluation set (it is ambiguous for any acoustic detector; option E covers it).
- **Two languages.** `fr-de` shares one encoder; the language embedding is added at the encoder input and the decoder output is language specific. Train one head on both languages (the PoC used
  German only).
- **Size of the head's input window.** 2 s (50 frames) is fixed by the Rust code; the PoC kept it.

### 5.4 Optional Rust-side changes (none needed for the head itself)

- Expose the thresholds and silence counters (`6`, `12`, `75`, `40`, `P > 0.5`) as `Options`, so a model without a head can use a shorter fallback (option A) and a model with one can trade
  latency against false cuts.
- Report the head's probability on every pause (`Event::Eou` already exists) so a host can apply its own rule.
- Resolve the `EOU_TOKEN = 12` question (section 2).

### 5.5 Effort

| Step | Estimate |
|---|---|
| Proof of concept (done) | about a day |
| Real conversational data, labels, 8 kHz augmentation | 2-5 days, mostly data work |
| Retrain, choose the threshold on the streaming harness, per-language check | 1-2 days |
| Thresholds as `Options`, tests, release of the new `.tzf` | 1-2 days |

The same recipe applies to the other 11 Zipformer2 models (the encoder loads into the same icefall module for all of them; checked). The 26 Zapformer models need a PyTorch version of their encoder first.

## 6. Files

All in `onnx_poc/eou_poc/` unless noted; they need the setup of `onnx_poc/` (icefall sources, exported ONNX models, `ONNX_POC_WORK`, `TZF_PATH`).

| File | Purpose |
|---|---|
| `make_samples.py` | builds the sample list (cut points and labels) from the evaluation turns and tinyasr's word times |
| `features.py` | encoder frames, valid count, decoder vector per sample (ONNX + numpy), parallel with `--part K/N` |
| `train_head.py` | the head as a PyTorch module, training, evaluation, punctuation baseline |
| `add_head.py` | writes a copy of a `.tzf` with the trained `eou_head.*` tensors |
| `runner_stream.c` | real-time streaming test of the C API (`gcc -I include runner_stream.c target/release/libtinyasr.a -lm -lpthread -ldl`) |
| `make_stream_sets.py`, `stream_analyze.py` | the streaming test sets (stream2, stream3) and the latency / cut / WER report |
| `../tzf.py` | now records the byte offsets (`count_off`, `pieces_off`) that `add_head.py` needs |

Order: `make_samples.py` -> `features.py --part k/6` (6 processes) -> `train_head.py` -> `add_head.py` -> `runner_stream` -> `stream_analyze.py`.
The streaming numbers come from single runs; differences of a few percent (for example 2.48 % against 2.24 % WER on 1 208 words) are noise. The numbers in section 3 come from
a first random set of 90 turns; the exact turn lists of sections 5.2 differ from what `make_stream_sets.py` regenerates (same design, different random draws).
