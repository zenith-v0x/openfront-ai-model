"""Resolve ONNX model files: explicit --model-path, or --model-id download.

No ONNX is published for ppo_v11 on HF (checked 2026: both
djmango/openfront-rl and djmango/openfront-tile-autoencoder contain only
safetensors; the ONNX files in djmango's fork under resources/webbot/models
belong to an older feedforward checkpoint family). So --model-id downloads
the safetensors from HF and exports locally, which needs torch (the
[export] extra). The [ai] runtime extra alone can only load pre-exported
ONNX from --model-path.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from .config import (
    AE_COARSE_FILE, AE_FINE_FILE, AE_REPO, ONNX_AE_COARSE, ONNX_AE_FINE,
    ONNX_POLICY, POLICY_FILE, POLICY_MANIFEST, POLICY_REPO,
)


def cache_root() -> Path:
    import os
    base = os.environ.get("OPENFRONT_AI_CACHE") or str(Path.home() / ".cache" / "openfront-ai-model")
    return Path(base)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_onnx_dir(model_path=None, model_id=None, ae_model_id=None) -> Path:
    if model_path:
        d = Path(model_path)
        missing = [n for n in (ONNX_POLICY, ONNX_AE_FINE, ONNX_AE_COARSE) if not (d / n).exists()]
        if missing:
            raise FileNotFoundError(f"{d} missing ONNX files {missing}")
        return d
    repo = model_id or POLICY_REPO
    ae_repo = ae_model_id or AE_REPO
    root = cache_root()
    onnx_dir = root / "onnx"
    if all((onnx_dir / n).exists() for n in (ONNX_POLICY, ONNX_AE_FINE, ONNX_AE_COARSE)):
        return onnx_dir
    # download safetensors (MIT-licensed weights; not vendored in this repo)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise RuntimeError(
            "huggingface_hub not installed; pip install '.[ai]' or pass --model-path") from e
    hf_dir = root / "hf"
    policy = Path(hf_hub_download(repo, POLICY_FILE, cache_dir=str(root / "hf-cache")))
    Path(hf_hub_download(repo, POLICY_MANIFEST, cache_dir=str(root / "hf-cache")))
    ae_f = Path(hf_hub_download(ae_repo, AE_FINE_FILE, cache_dir=str(root / "hf-cache")))
    ae_c = Path(hf_hub_download(ae_repo, AE_COARSE_FILE, cache_dir=str(root / "hf-cache")))
    hf_dir.mkdir(parents=True, exist_ok=True)
    try:
        from .policy_onnx import export_all
    except ImportError as e:
        raise RuntimeError(
            "torch/safetensors not installed, cannot export ONNX from safetensors; "
            "run `pip install '.[export]'` then `openfront-ai export`") from e
    export_all(policy, ae_f, ae_c, onnx_dir)
    return onnx_dir
