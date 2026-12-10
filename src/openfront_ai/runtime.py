"""onnxruntime inference: AE encoders (fine+coarse) + recurrent policy.

The exported policy graph is stateless across calls by construction: the
packed LSTM state [h|c] (1024,) is an explicit input/output pair, threaded
by the caller (strategy.py). Verified against policy.rs RecurrentCore:
reset_mask zeroes the packed state before the step, gates are
input/forget/cell/output chunks of lstm_input(cat[h_trunk, ctx]) +
lstm_hidden(h_prev).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import ONNX_AE_COARSE, ONNX_AE_FINE, ONNX_POLICY, RECURRENT_STATE
from .decode import sample_choice
from .policy_onnx import POLICY_INPUTS, POLICY_OUTPUTS


class OnnxPolicy:
    def __init__(self, model_dir, providers=None):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        self.dir = model_dir
        providers = providers or ["CPUExecutionProvider"]
        self.providers = providers
        missing = [n for n in (ONNX_POLICY, ONNX_AE_FINE, ONNX_AE_COARSE)
                   if not (model_dir / n).exists()]
        if missing:
            raise FileNotFoundError(
                f"ONNX model dir {model_dir} missing {missing}; export with "
                "`openfront-ai export` (needs the [export] extra) or pass --model-path")
        self.ae_fine = ort.InferenceSession(str(model_dir / ONNX_AE_FINE), providers=providers)
        self.ae_coarse = ort.InferenceSession(str(model_dir / ONNX_AE_COARSE), providers=providers)
        self.policy = ort.InferenceSession(str(model_dir / ONNX_POLICY), providers=providers)

    def input_names(self):
        return [i.name for i in self.policy.get_inputs()]

    def encode_ae(self, owners_slotted: np.ndarray, terrain3: np.ndarray):
        """owners (hr,wr) uint8 slots, terrain (3,hr,wr) f32 ->
        (z_fine (32,gh,gw), z_coarse (32,cgh,cgw)) f32."""
        feed = {"owners": owners_slotted[None].astype(np.int64),
                "terrain": terrain3[None].astype(np.float32)}
        zf = self.ae_fine.run(None, feed)[0][0]
        zc = self.ae_coarse.run(None, feed)[0][0]
        return zf, zc

    def act(self, bundle, context: np.ndarray, state_in: np.ndarray,
            reset: bool, rng: np.random.Generator, greedy: bool = False):
        feeds = {
            "grid_fine": bundle.grid_fine[None].astype(np.float32),
            "grid_valid_fine": bundle.grid_valid_fine[None].astype(np.float32),
            "grid_coarse": bundle.grid_coarse[None].astype(np.float32),
            "coarse_valid": bundle.coarse_valid[None].astype(np.float32),
            "local": bundle.local[None].astype(np.float32),
            "players": bundle.players[None].astype(np.float32),
            "pmask": bundle.pmask[None].astype(np.float32),
            "units": bundle.units[None].astype(np.float32),
            "umask": bundle.umask[None].astype(np.float32),
            "scalars": bundle.scalars[None].astype(np.float32),
            "legal_actions": bundle.legal_actions[None].astype(np.float32),
            "legal_build": bundle.legal_build[None].astype(np.float32),
            "legal_nuke": bundle.legal_nuke[None].astype(np.float32),
            "context": np.asarray(context, np.float32)[None],
            "state_in": np.asarray(state_in, np.float32)[None],
            "reset_mask": np.array([1.0 if reset else 0.0], np.float32),
        }
        outs = self.policy.run(None, feeds)
        _short = ["action", "player", "unit", "tile_coarse", "tile_fine",
                  "build", "nuke", "quantity", "value"]
        logits = {name: outs[i][0] for i, name in enumerate(_short)}
        state_out = outs[-1][0].astype(np.float32)
        if state_out.shape != (RECURRENT_STATE,):
            raise RuntimeError(f"state_out shape {state_out.shape}, want {(RECURRENT_STATE,)}")
        for k, v in logits.items():
            if not np.isfinite(v).all():
                # policy.rs sanitizes trunk activations; a non-finite head
                # output here means a corrupt obs/graph, surface it loudly
                raise RuntimeError(f"non-finite policy output {k}")
        choice = sample_choice(logits, bundle, rng, greedy=greedy)
        # masked action probabilities for harness/debug reporting
        from .decode import _sanitize
        x = _sanitize(logits["action"])
        x = x - x.max()
        probs = np.exp(x); probs /= probs.sum()
        return choice, logits, state_out, probs
