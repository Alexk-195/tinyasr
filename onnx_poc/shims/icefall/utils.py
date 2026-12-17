"""Minimal stand-in for icefall.utils (only what icefall's zipformer.py / scaling.py import)."""
from contextlib import contextmanager
import torch


@contextmanager
def torch_autocast(device_type="cuda", **kwargs):
    with torch.amp.autocast(device_type=device_type, **kwargs):
        yield


def is_jit_tracing():
    return torch.jit.is_tracing() or torch.jit.is_scripting()
