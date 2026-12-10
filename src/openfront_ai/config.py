"""Model specification constants for djmango/openfront-rl ppo_v11 (update 2561).

Every table here is derived from the upstream sources cited inline, pinned to
the code state the checkpoint was trained with (HF syncs through
2026-08-12; the next feat/policy changes landed 2026-08-25+ for the separate
duo run and are incompatible with these weights).

Sources (djmango/openfront-ai unless noted):
- manifest: HuggingFace djmango/openfront-rl `ppo_v11/manifest.json`
  at repo sha 2e76d885e869e51d6542a30f9b0b0f5a952083e1 (update 2561,
  stage 26, schema v3, P_FEAT=28, N_SCALARS=11).
- feat layout: rust/ofcore/src/feat.rs @ 4096034bdb6077e6a66737abefe2fd58fb6433c2
  ("V11 plan: LSTM, entity obs..." 2026-07-25). HEAD of that file today is
  P_FEAT=30/N_SCALARS=12 (duo additions f28/f29 + team_map scalar, teammate
  clut painting); those columns do not exist in this checkpoint
  (`player_in.weight` is [160, 28], trunk1 input width 1131 implies
  11 scalars), so this module implements the 28/11 layout.
- policy dims: rust/oftrain/src/policy.rs @ same commit (HIDDEN=768, GC=384).
- ACTIONS/BUILD_TYPES/NUKE_TYPES: rust/ofcore/src/feat.rs @ same commit.
"""
from __future__ import annotations

# --- grid / observation dims (feat.rs, policy.rs) ---
REGION = 8
MAX_SLOTS = 128
LATENT_C = 32
N_STATIC = 6
N_TRANSIENT = 57
EGO_CH = 3
DB_CH = 1
C_GRID = LATENT_C + N_STATIC + EGO_CH + DB_CH + N_TRANSIENT  # 99
C_GRID_FINE = C_GRID + 1  # 100 (99 + grid_valid channel, added by foveate)
P_FEAT = 28
U_FEAT = 12
MAX_UNITS = 32
N_SCALARS = 11
LOCAL = 64
N_LOCAL = 5
GW_MAX = 250  # fixed stride for global tile-region indices (feat.rs)
GH_MAX = 150
IS_LAND_BIT = 7
SHORELINE_BIT = 6
MAG_MASK = 0x1F
IMPASSABLE_MAGNITUDE = 31
OWNER_MASK = 0x0FFF
FALLOUT_BIT = 13
DEFENSE_BONUS_BIT = 14

# --- policy dims (policy.rs) ---
HIDDEN = 768
GC = 384
PC = 160
UC = 128
LC = 64
BLOCKS = 6
N_HEAD = 4
TF_LAYERS = 2
FOVEATE_SIZE = 48
RECURRENT_HIDDEN = 512
RECURRENT_STATE = 2 * RECURRENT_HIDDEN  # packed [h | c]
CONTEXT_FLOATS = 14
CONTEXT_EMBEDDED = 128
MASKED_NEG = -1e9

# --- action surface (feat.rs ACTIONS / BUILD_TYPES / NUKE_TYPES) ---
ACTIONS = [
    "noop", "attack", "expand", "boat", "build", "launch_nuke",
    "alliance_request", "alliance_reject", "break_alliance", "donate_gold",
    "donate_troops", "embargo", "retreat", "spawn", "upgrade_structure",
    "move_warship", "cancel_boat", "delete_unit", "embargo_stop",
    "target_player", "alliance_extension",
]
BUILD_TYPES = [
    "City", "Port", "Defense Post", "Missile Silo", "SAM Launcher",
    "Factory", "Warship",
]
NUKE_TYPES = [
    ("Atom Bomb", True),
    ("Atom Bomb", False),
    ("Hydrogen Bomb", True),
    ("Hydrogen Bomb", False),
    ("MIRV", None),
]
NUKE_UNITS = ["Atom Bomb", "Hydrogen Bomb", "MIRV"]
N_ACTIONS = len(ACTIONS)
N_BUILD = len(BUILD_TYPES)
N_NUKE = len(NUKE_TYPES)

# NEEDS_* tables: policy.rs act-time gating (used for Choice fields + context).
# NOTE feat.rs::needs_tile is wider (also upgrade/cancel_boat/delete_unit);
# training Choice gating uses policy.rs (train.rs choice_from_act_values).
NEEDS_PLAYER = {
    "attack", "alliance_request", "alliance_reject", "break_alliance",
    "donate_gold", "donate_troops", "embargo", "retreat", "embargo_stop",
    "target_player", "alliance_extension",
}
NEEDS_TILE = {"boat", "build", "launch_nuke", "spawn", "move_warship"}
REFINE_TILE = {"spawn", "build"}
NEEDS_UNIT = {"upgrade_structure", "delete_unit", "cancel_boat", "move_warship"}
NEEDS_QUANTITY = {"attack", "expand", "boat", "donate_gold", "donate_troops"}

# Unit class order (feat.rs unit_class); first N_STATIC are static planes.
UNIT_CLASSES = [
    "City", "Port", "Defense Post", "Missile Silo", "SAM Launcher",
    "Factory", "Warship", "Transport", "Trade Ship", "Atom Bomb",
    "Hydrogen Bomb", "MIRV", "SAMMissile", "MIRV Warhead", "Train",
]
UNIT_CLASS = {name: i for i, name in enumerate(UNIT_CLASSES)}
STATIC_TYPES = UNIT_CLASSES[:N_STATIC]

# Transient plane base offsets (feat.rs TR_*); each is own/ally/enemy triplet.
TR = {
    "warship": 0, "transport": 3, "transport_dest": 6, "trade": 9,
    "trade_dest": 12, "nuke": 15, "nuke_impact": 18, "nuke_samlock": 21,
    "construction": 24, "sam_missile": 27, "sam_missile_impact": 30,
    "mirv_warhead": 33, "mirv_warhead_impact": 36, "train": 39,
    "silo_cooldown": 42, "sam_cooldown": 45, "station": 48,
    "attack_src": 51, "attack_retreat": 54,
}

# action-outcome-v1 context column indices (policy.rs CONTEXT_*; vecenv.rs
# ActionOutcome::as_floats order).
CTX_ACTION = 0
CTX_PLAYER = 1
CTX_TILE = 2
CTX_BUILD = 3
CTX_NUKE = 4
CTX_SUCCESS = 5
CTX_WASTED = 6
CTX_TARGET_ID = 7
CTX_TARGET_Y = 8
CTX_TARGET_X = 9
CTX_QUANTITY = 10
CTX_COMMITMENT_AGE = 11
CTX_HAD_ACTION = 12
CTX_TARGET_KIND = 13

DECISION_TICKS = 15  # curriculum decision cadence (ofcore curriculum.rs)

# --- published model coordinates ---
POLICY_REPO = "djmango/openfront-rl"
POLICY_FILE = "ppo_v11/latest.safetensors"
POLICY_MANIFEST = "ppo_v11/manifest.json"
AE_REPO = "djmango/openfront-tile-autoencoder"
AE_FINE_FILE = "ae_v32_nostatic_d8c32.encoder.safetensors"
AE_COARSE_FILE = "ae_v32_nostatic_d16c32.encoder.safetensors"
# HF repo revisions the weights above were taken from (verified by download;
# policy sha256 7836a2c3... matches the HF sync commit message).
POLICY_REPO_SHA = "2e76d885e869e51d6542a30f9b0b0f5a952083e1"
AE_REPO_SHA = "e4e4d954c4d4655a914b00bb2317c6d4cafd9893"
POLICY_SHA256 = "7836a2c31aa71617e681ac64db147cae88c20bd1c1382a0c258f0a87fdb1a266"
AE_FINE_SHA256 = "3ee22529f299c8a8bcb6cd978697764cd5e4ed2ff7a7015672f9e193827128bb"
AE_COARSE_SHA256 = "288d018b887259d59188691d8ad977cd43c0bb7c81b6d4b3895f620154785ce5"
UPSTREAM_SPEC_COMMIT = "4096034bdb6077e6a66737abefe2fd58fb6433c2"
UPSTREAM_HEAD_AT_RESEARCH = "474536340480659c53d9a9e497b08fa1fefb9589"

ONNX_AE_FINE = "ae_encoder_d8.onnx"
ONNX_AE_COARSE = "ae_encoder_d16.onnx"
ONNX_POLICY = "policy.onnx"
