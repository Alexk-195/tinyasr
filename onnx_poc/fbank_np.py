"""Kaldi-style 80-bin log-mel fbank in numpy, as tinyasr's src/fbank.rs computes it (documented in architecture.md section 3.2):
25 ms Povey window, 10 ms hop, snip_edges = false (frame i centred on sample 160 i + 80, mirrored outside the signal), DC removal,
pre-emphasis 0.97, 512-point power spectrum, 80 triangular mel filters 20-7600 Hz (HTK mel 1127 ln(1 + f/700), not area normalised),
natural log floored at float32 eps, no dither, no CMVN."""
import numpy as np

LEN, SHIFT, FFT, BINS = 400, 160, 512, 80
_win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(LEN) / (LEN - 1))) ** 0.85


def _mel(f):
    return 1127.0 * np.log(1.0 + f / 700.0)


def _filters():
    lo, hi = _mel(20.0), _mel(7600.0)
    delta = (hi - lo) / (BINS + 1)
    fb = np.zeros((BINS, FFT // 2), np.float64)
    freqs = _mel(np.arange(FFT // 2) * 16000.0 / FFT)
    for b in range(BINS):
        left, center, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
        up = (freqs - left) / (center - left)
        down = (right - freqs) / (right - center)
        fb[b] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


_fb = _filters()


def num_frames(n):
    return (n + SHIFT // 2) // SHIFT


def fbank(x):
    x = np.asarray(x, np.float32)
    n = len(x)
    t = num_frames(n)
    idx = np.arange(t)[:, None] * SHIFT + 80 - LEN // 2 + np.arange(LEN)[None, :]      # window start = 160 i + 80 - 200
    idx = np.where(idx < 0, -idx - 1, idx)                                          # mirror before the start
    idx = np.where(idx >= n, 2 * n - 1 - idx, idx)                                  # mirror after the end
    fr = x[np.clip(idx, 0, n - 1)].astype(np.float64)
    fr -= fr.mean(1, keepdims=True)
    prev = np.concatenate([fr[:, :1], fr[:, :-1]], 1)
    fr = (fr - 0.97 * prev) * _win
    spec = np.abs(np.fft.rfft(fr, FFT, axis=1))[:, : FFT // 2] ** 2
    mel = spec.astype(np.float32) @ _fb.T
    return np.log(np.maximum(mel, np.finfo(np.float32).eps)).astype(np.float32)
