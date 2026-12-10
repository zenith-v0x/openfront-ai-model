"""Inference-only ppo_v11 strategy for the OpenFront headless client.

Weights are not vendored here: they are MIT-licensed on HuggingFace
(djmango/openfront-rl, djmango/openfront-tile-autoencoder) and fetched /
exported on demand (see download.py). This package's own code is
AGPL-3.0-or-later, matching the headless client it builds on.
"""
from __future__ import annotations

__all__ = ["ONNXPolicyStrategy"]


def __getattr__(name):
    if name == "ONNXPolicyStrategy":
        from .strategy import ONNXPolicyStrategy
        return ONNXPolicyStrategy
    raise AttributeError(name)
