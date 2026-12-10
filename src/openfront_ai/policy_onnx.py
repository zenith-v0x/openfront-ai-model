"""PyTorch mirror of the oftrain PolicyNet (checkpoint-era) + ONNX exporter.

Rebuilt from rust/oftrain/src/policy.rs @ 4096034b and
rust/oftrain/src/ae.rs: grid towers (GC=384, 6 residual blocks), player
transformer (post-norm, 2 layers), unit tokens, local net, LSTM
RecurrentCore (action-outcome-v1 context, packed [h|c] state, zero-init
residual at training time -- weights here are the trained ones), and all
heads. This is NOT upstream's webbot_export/policy.py: that sluice is a
smaller feedforward network for an older checkpoint family and explicitly
rejects recurrent schema v2/v3 checkpoints ("recurrent oftrain architecture
schema v2 is not supported by the webbot_export Policy mapping",
webbot_export/safetensors.py). ppo_v11 is schema v3 with an LSTM, so the
exporter had to be written against policy.rs directly. Key mapping from
the Rust safetensors names is strict (every tensor consumed, shapes checked).

Foveation (crop to 48x48 + origins) is done host-side in obs.py, exactly as
oftrain's compact rollout path materializes it (policy.rs
`compact_observation`); the exported graph consumes the already-cropped
fine grid plus the full-map coarse grid.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import (
    BLOCKS, C_GRID, C_GRID_FINE, CONTEXT_EMBEDDED, CONTEXT_FLOATS, GC, HIDDEN,
    LATENT_C, LC, MASKED_NEG, MAX_SLOTS, MAX_UNITS, N_ACTIONS, N_BUILD,
    N_HEAD, N_LOCAL, N_NUKE, N_SCALARS, PC, P_FEAT, RECURRENT_HIDDEN,
    TF_LAYERS, UC, U_FEAT,
)


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x, valid):
        h = F.silu(self.conv1(x))
        if valid is not None:
            h = h * valid
        r = self.conv2(h)
        if valid is not None:
            r = r * valid
        out = F.silu(x + r)
        if valid is not None:
            out = out * valid
        return out


class GridTower(nn.Module):
    def __init__(self, c_in: int):
        super().__init__()
        self.stem = nn.Conv2d(c_in, GC, 3, padding=1)
        self.blocks = nn.ModuleList([ResBlock(GC) for _ in range(BLOCKS)])

    def forward(self, x, valid=None):
        h = F.silu(self.stem(x))
        if valid is not None:
            h = h * valid
        for b in self.blocks:
            h = b(h, valid)
        return h


class LocalNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(N_LOCAL, 32, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, stride=2, padding=1)
        self.c3 = nn.Conv2d(64, LC, 3, stride=2, padding=1)

    def forward(self, x):
        h = F.silu(self.c1(x))
        h = F.silu(self.c2(h))
        h = F.silu(self.c3(h))
        return F.adaptive_avg_pool2d(h, 1).flatten(1)


class EncoderLayer(nn.Module):
    """policy.rs EncoderLayer: post-norm transformer layer, batch_first."""

    def __init__(self, d: int, ff: int):
        super().__init__()
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x, key_pad_bias):
        b, s, d = x.shape
        hd = d // N_HEAD

        def split(t):
            return t.view(b, s, N_HEAD, hd).permute(0, 2, 1, 3)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
        scores = q @ k.transpose(-2, -1) / (hd ** 0.5) + key_pad_bias
        attn = F.softmax(scores, dim=-1) @ v
        attn = attn.permute(0, 2, 1, 3).contiguous().view(b, s, d)
        x = self.ln1(x + self.out(attn))
        x = self.ln2(x + self.ff2(F.relu(self.ff1(x))))
        return x


class RecurrentCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_action = nn.Embedding(N_ACTIONS + 1, 32)
        self.context_player = nn.Embedding(MAX_SLOTS + 1, 16)
        self.context_target_kind = nn.Embedding(4, 8)
        self.context_build = nn.Embedding(N_BUILD + 1, 8)
        self.context_nuke = nn.Embedding(N_NUKE + 1, 8)
        self.context_projection = nn.Linear(80, CONTEXT_EMBEDDED)
        self.lstm_input = nn.Linear(HIDDEN + CONTEXT_EMBEDDED, 4 * RECURRENT_HIDDEN)
        self.lstm_hidden = nn.Linear(RECURRENT_HIDDEN, 4 * RECURRENT_HIDDEN)
        self.residual = nn.Linear(RECURRENT_HIDDEN, HIDDEN)

    @staticmethod
    def _category(context, col, classes):
        # -1 sentinel -> index 0; clamp to vocab-1 (policy.rs category())
        return (context[:, col].to(torch.int64) + 1).clamp(0, classes)

    def encode_context(self, context):
        a = self.context_action(self._category(context, 0, N_ACTIONS))
        p = self.context_player(self._category(context, 1, MAX_SLOTS))
        tk = self.context_target_kind(self._category(context, 13, 3))
        b = self.context_build(self._category(context, 3, N_BUILD))
        n = self.context_nuke(self._category(context, 4, N_NUKE))
        tid = context[:, 7]
        tid = tid.sign() * torch.log1p(tid.abs()) / 16.0
        commit = torch.log1p(context[:, 11].clamp_min(0.0)) / 8.0
        cont = torch.stack([
            context[:, 8], context[:, 9], context[:, 10], context[:, 5],
            context[:, 6], tid, commit, context[:, 12],
        ], dim=1)
        return F.silu(self.context_projection(torch.cat([a, p, tk, b, n, cont], dim=1)))

    def forward(self, trunk, context, state_in, reset_mask):
        keep = (1.0 - reset_mask.to(trunk.dtype).view(-1, 1))
        state = state_in * keep
        h = state[:, :RECURRENT_HIDDEN]
        c = state[:, RECURRENT_HIDDEN:]
        gates = self.lstm_input(torch.cat([trunk, self.encode_context(context)], dim=1)) \
            + self.lstm_hidden(h)
        i, f, g, o = gates.chunk(4, dim=1)
        c_out = f.sigmoid() * c + i.sigmoid() * g.tanh()
        h_out = o.sigmoid() * c_out.tanh()
        state_out = torch.cat([h_out, c_out], dim=1)
        return trunk + self.residual(h_out), state_out


class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid_coarse_net = GridTower(C_GRID)
        self.grid_fine_net = GridTower(C_GRID_FINE)
        self.local_net = LocalNet()
        self.player_in = nn.Linear(P_FEAT, PC)
        self.unit_in = nn.Linear(U_FEAT, UC)
        self.tf_layers = nn.ModuleList(
            [EncoderLayer(PC, 2 * PC) for _ in range(TF_LAYERS)])
        self.trunk1 = nn.Linear(2 * GC + PC + UC + LC + N_SCALARS, HIDDEN)
        self.trunk2 = nn.Linear(HIDDEN, HIDDEN)
        self.recurrent = RecurrentCore()
        self.head_action = nn.Linear(HIDDEN, N_ACTIONS)
        self.head_player_q = nn.Linear(HIDDEN, PC)
        self.head_unit_q = nn.Linear(HIDDEN, UC)
        self.head_tile_coarse = nn.Sequential(
            nn.Conv2d(GC + HIDDEN, 256, 1), nn.Conv2d(256, 1, 1))
        self.head_tile_fine = nn.Sequential(
            nn.Conv2d(GC + HIDDEN, 256, 1), nn.Conv2d(256, 1, 1))
        self.head_build = nn.Linear(HIDDEN, N_BUILD)
        self.head_nuke = nn.Linear(HIDDEN, N_NUKE)
        self.head_quantity = nn.Linear(HIDDEN, 2)
        self.head_value = nn.Linear(HIDDEN, 1)

    @staticmethod
    def _sanitize(t):
        return torch.nan_to_num(t, nan=0.0, posinf=1e4, neginf=-1e4)

    def forward(self, grid_fine, grid_valid_fine, grid_coarse, coarse_valid,
                local, players, pmask, units, umask, scalars,
                legal_actions, legal_build, legal_nuke, context,
                state_in, reset_mask):
        gc_valid = coarse_valid.unsqueeze(1)
        gc_map = self.grid_coarse_net(grid_coarse, gc_valid) * gc_valid
        gc_pool = gc_map.sum(dim=(2, 3)) / gc_valid.sum(dim=(2, 3)).clamp(min=1.0)
        gf_valid = grid_valid_fine.unsqueeze(1)
        gf_map = self.grid_fine_net(grid_fine) * gf_valid
        gf_pool = gf_map.sum(dim=(2, 3)) / gf_valid.sum(dim=(2, 3)).clamp(min=1.0)

        p = self.player_in(players)
        key_pad_bias = (pmask - 1.0).view(-1, 1, 1, pmask.shape[1]) * (-MASKED_NEG)
        for layer in self.tf_layers:
            p = layer(p, key_pad_bias)
        m = pmask.unsqueeze(-1)
        p_pool = (p * m).sum(1) / m.sum(1).clamp(min=1.0)

        u = self.unit_in(units)
        um = umask.unsqueeze(-1)
        u_pool = (u * um).sum(1) / um.sum(1).clamp(min=1.0)

        l_pool = self.local_net(local)
        h = self.trunk1(torch.cat([gc_pool, gf_pool, p_pool, u_pool, l_pool, scalars], dim=-1))
        h = self.trunk2(F.silu(h))
        h = F.silu(h)
        h = self._sanitize(h)
        gc_map = self._sanitize(gc_map)
        gf_map = self._sanitize(gf_map)
        p = self._sanitize(p)
        u = self._sanitize(u)

        h, state_out = self.recurrent(h, context, state_in, reset_mask)

        act = self.head_action(h) + (legal_actions - 1.0) * (-MASKED_NEG)
        player_logits = torch.einsum("bd,bsd->bs", self.head_player_q(h), p)
        unit_logits = torch.einsum("bd,bsd->bs", self.head_unit_q(h), u)

        def tile_head(head, fmap):
            hb = h[:, :, None, None].expand(-1, -1, fmap.shape[2], fmap.shape[3])
            return head(torch.cat([fmap, hb], dim=1)).flatten(1)

        tile_coarse = tile_head(self.head_tile_coarse, gc_map)
        tile_fine = tile_head(self.head_tile_fine, gf_map)
        build = self.head_build(h) + (legal_build - 1.0) * (-MASKED_NEG)
        nuke = self.head_nuke(h) + (legal_nuke - 1.0) * (-MASKED_NEG)
        quantity = self.head_quantity(h)
        v = torch.nan_to_num(self.head_value(h).squeeze(-1), nan=0.0, posinf=1e12, neginf=-1e12)
        value = v / (v.abs() / 5.0e3 + 1.0)
        return (act, player_logits, unit_logits, tile_coarse, tile_fine,
                build, nuke, quantity, value, state_out)


_GRID_RE = re.compile(r"^(grid_(?:coarse|fine))\.(stem|block\.(\d+)\.(conv[12]))\.(weight|bias)$")
_TF_RE = re.compile(r"^tf\.(\d+)\.(q|k|v|out|ln1|ln2|ff1|ff2)\.(weight|bias)$")


def _map_key(rust_key: str) -> str | None:
    m = _GRID_RE.match(rust_key)
    if m:
        tower, layer, block, _conv, param = m.groups()
        prefix = f"{tower}_net"
        if layer == "stem":
            return f"{prefix}.stem.{param}"
        conv = layer.split(".")[-1]
        return f"{prefix}.blocks.{int(block)}.{conv}.{param}"
    m = _TF_RE.match(rust_key)
    if m:
        layer, part, param = m.groups()
        return f"tf_layers.{layer}.{part}.{param}"
    prefixes = {
        "local.c1": "local_net.c1", "local.c2": "local_net.c2", "local.c3": "local_net.c3",
        "trunk1": "trunk1", "trunk2": "trunk2",
        "head_action": "head_action", "head_player_q": "head_player_q",
        "head_unit_q": "head_unit_q", "head_build": "head_build",
        "head_nuke": "head_nuke", "head_quantity": "head_quantity",
        "head_value": "head_value",
        "recurrent.context_action": "recurrent.context_action",
        "recurrent.context_player": "recurrent.context_player",
        "recurrent.context_target_kind": "recurrent.context_target_kind",
        "recurrent.context_build": "recurrent.context_build",
        "recurrent.context_nuke": "recurrent.context_nuke",
        "recurrent.context_projection": "recurrent.context_projection",
        "recurrent.lstm_input": "recurrent.lstm_input",
        "recurrent.lstm_hidden": "recurrent.lstm_hidden",
        "recurrent.residual": "recurrent.residual",
        "player_in": "player_in", "unit_in": "unit_in",
    }
    for rust, py in prefixes.items():
        if rust_key.startswith(rust + "."):
            return py + rust_key[len(rust):]
    if rust_key == "htc1.weight" or rust_key == "htc1.bias":
        return "head_tile_coarse.0." + rust_key.split(".")[1]
    if rust_key == "htc2.weight" or rust_key == "htc2.bias":
        return "head_tile_coarse.1." + rust_key.split(".")[1]
    if rust_key == "htf1.weight" or rust_key == "htf1.bias":
        return "head_tile_fine.0." + rust_key.split(".")[1]
    if rust_key == "htf2.weight" or rust_key == "htf2.bias":
        return "head_tile_fine.1." + rust_key.split(".")[1]
    return None


def load_policy(path) -> PolicyNet:
    from safetensors.torch import load_file

    policy = PolicyNet()
    src = load_file(str(path), device="cpu")
    expected = policy.state_dict()
    mapped = {}
    for k, t in src.items():
        target = _map_key(k)
        if target is None:
            raise ValueError(f"unmapped oftrain tensor: {k}")
        if target in mapped:
            raise ValueError(f"duplicate mapped tensor: {target}")
        mapped[target] = t
    missing = sorted(set(expected) - set(mapped))
    extra = sorted(set(mapped) - set(expected))
    if missing or extra:
        raise ValueError(f"strict key mismatch: missing={missing} extra={extra}")
    bad = {k: (tuple(mapped[k].shape), tuple(expected[k].shape))
           for k in expected if mapped[k].shape != expected[k].shape}
    if bad:
        raise ValueError(f"shape mismatch: {bad}")
    policy.load_state_dict(mapped, strict=True)
    policy.eval()
    return policy


def _conv_gn(c_in: int, c_out: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1),
        nn.GroupNorm(8, c_out),
        nn.SiLU(),
    )


class SpatialAEEncoder(nn.Module):
    """ofae/oftrain encoder (ae.rs SpatialAE), keys match encoder safetensors."""

    def __init__(self, latent_down: int = 8, latent_c: int = 32):
        super().__init__()
        if latent_down not in (8, 16):
            raise ValueError(latent_down)
        self.owner_emb = nn.Embedding(MAX_SLOTS, 8)
        stem = [
            _conv_gn(11, 32, 1), _conv_gn(32, 64, 2),
            _conv_gn(64, 96, 2), _conv_gn(96, 128, 2),
        ]
        if latent_down == 16:
            stem.append(_conv_gn(128, 128, 2))
        self.enc_stem = nn.Sequential(*stem)
        self.enc_fuse = nn.Sequential(_conv_gn(128, 128, 1), nn.Conv2d(128, latent_c, 1))

    def forward(self, owners, terrain):
        emb = self.owner_emb(owners).permute(0, 3, 1, 2)
        return self.enc_fuse(self.enc_stem(torch.cat([emb, terrain], dim=1)))


def load_ae_encoder(path, latent_down: int) -> SpatialAEEncoder:
    from safetensors.torch import load_file

    meta = {}
    meta_path = Path(path).with_suffix(".json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
    if int(meta.get("latent_down", latent_down)) != latent_down:
        raise ValueError(f"AE {path} latent_down mismatch")
    ae = SpatialAEEncoder(latent_down=latent_down)
    ae.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    ae.eval()
    return ae


POLICY_INPUTS = [
    "grid_fine", "grid_valid_fine", "grid_coarse", "coarse_valid", "local",
    "players", "pmask", "units", "umask", "scalars", "legal_actions",
    "legal_build", "legal_nuke", "context", "state_in", "reset_mask",
]
POLICY_OUTPUTS = [
    "action_logits", "player_logits", "unit_logits", "tile_coarse_logits",
    "tile_fine_logits", "build_logits", "nuke_logits", "quantity_params",
    "value", "state_out",
]


def policy_dummy(cgh: int = 8, cgw: int = 8):
    g = torch.Generator().manual_seed(0)
    rand = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return (
        rand(1, C_GRID_FINE, 48, 48), torch.ones(1, 48, 48),
        rand(1, C_GRID, cgh, cgw), torch.ones(1, cgh, cgw),
        rand(1, N_LOCAL, 64, 64), rand(1, MAX_SLOTS, P_FEAT),
        torch.cat([torch.ones(1, 5), torch.zeros(1, MAX_SLOTS - 5)], dim=1),
        rand(1, MAX_UNITS, U_FEAT), torch.zeros(1, MAX_UNITS),
        rand(1, N_SCALARS), torch.ones(1, N_ACTIONS),
        torch.ones(1, N_BUILD), torch.ones(1, N_NUKE),
        torch.zeros(1, CONTEXT_FLOATS), torch.zeros(1, 2 * RECURRENT_HIDDEN),
        torch.zeros(1),
    )


def export_policy(policy: PolicyNet, out_dir) -> Path:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "policy.onnx"
    torch.onnx.export(
        policy, policy_dummy(), str(path),
        input_names=POLICY_INPUTS, output_names=POLICY_OUTPUTS,
        dynamic_axes={
            "grid_coarse": {0: "b", 2: "cgh", 3: "cgw"},
            "coarse_valid": {0: "b", 1: "cgh", 2: "cgw"},
            "tile_coarse_logits": {0: "b", 1: "flat_coarse"},
            "state_in": {0: "b"}, "state_out": {0: "b"},
        },
        opset_version=18, dynamo=False,
    )
    return path


def export_ae(ae: SpatialAEEncoder, out_dir, name: str) -> Path:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    owners = torch.randint(0, MAX_SLOTS, (1, 64, 64), dtype=torch.int64)
    terrain = torch.rand(1, 3, 64, 64)
    torch.onnx.export(
        ae, (owners, terrain), str(path),
        input_names=["owners", "terrain"], output_names=["z"],
        dynamic_axes={
            "owners": {0: "b", 1: "h", 2: "w"},
            "terrain": {0: "b", 2: "h", 3: "w"},
            "z": {0: "b", 2: "gh", 3: "gw"},
        },
        opset_version=18, dynamo=False,
    )
    return path


def export_all(policy_path, ae_fine_path, ae_coarse_path, out_dir) -> dict:
    from .config import ONNX_AE_COARSE, ONNX_AE_FINE, ONNX_POLICY

    out = Path(out_dir)
    policy = load_policy(policy_path)
    ae8 = load_ae_encoder(ae_fine_path, 8)
    ae16 = load_ae_encoder(ae_coarse_path, 16)
    with torch.no_grad():
        p = export_policy(policy, out)
        f = export_ae(ae8, out, ONNX_AE_FINE)
        c = export_ae(ae16, out, ONNX_AE_COARSE)
    return {"policy": str(p), "ae_fine": str(f), "ae_coarse": str(c)}


def verify_parity(policy: PolicyNet, ae8: SpatialAEEncoder, ae16: SpatialAEEncoder,
                  out_dir) -> dict:
    import numpy as np
    import onnxruntime as ort

    out_dir = Path(out_dir)
    results = {}
    for ae, name, down in ((ae8, "ae_encoder_d8.onnx", 8), (ae16, "ae_encoder_d16.onnx", 16)):
        owners = torch.randint(0, MAX_SLOTS, (1, 64, 64), dtype=torch.int64)
        terrain = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            zt = ae(owners, terrain).numpy()
        sess = ort.InferenceSession(str(out_dir / name), providers=["CPUExecutionProvider"])
        zo = sess.run(None, {"owners": owners.numpy(), "terrain": terrain.numpy()})[0]
        results[name] = float(np.abs(zt - zo).max())
    args = policy_dummy()
    with torch.no_grad():
        tout = [t.numpy() for t in policy(*args)]
    sess = ort.InferenceSession(str(out_dir / "policy.onnx"), providers=["CPUExecutionProvider"])
    oout = sess.run(None, {n: a.numpy() for n, a in zip(POLICY_INPUTS, args)})
    for n, t, o in zip(POLICY_OUTPUTS, tout, oout):
        results[n] = float(np.abs(t - o).max())
    return results
