"""Action sampling + intent translation + action-outcome context.

Ports (checkpoint-era upstream):
- rust/oftrain/src/policy.rs `act_from_forward` (masked hierarchical
  sampling: action -> player/unit/build/nuke heads, coarse tile then fine
  tile within the coarse cell for REFINE_TILE actions, Beta quantity head),
- rust/ofcore/src/translate.rs `translate` (region -> concrete tile with
  engine-validity filters, quantity scaling, slot -> pid),
- rust/oftrain/src/vecenv.rs `ActionOutcome` + `churn_action` (the
  action-outcome-v1 context threaded into the LSTM next decision).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass

import numpy as np

from .config import (
    BUILD_TYPES,
    FOVEATE_SIZE,
    GW_MAX,
    MASKED_NEG,
    NEEDS_PLAYER,
    NEEDS_QUANTITY,
    NEEDS_TILE,
    NEEDS_UNIT,
    NUKE_TYPES,
    REFINE_TILE,
    REGION,
)

LOGIT_CLAMP_MAX = 30.0
QUANTITY_AB_MAX = 1000.0


def _sanitize(logits: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(logits, dtype=np.float64), nan=0.0,
                      posinf=LOGIT_CLAMP_MAX, neginf=MASKED_NEG)
    return np.minimum(x, LOGIT_CLAMP_MAX)


def _sample(rng: np.random.Generator, logits: np.ndarray, greedy: bool) -> int:
    x = _sanitize(logits)
    if greedy:
        return int(np.argmax(x))
    x = x - x.max()
    p = np.exp(x)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        return int(rng.integers(len(x)))
    p /= s
    return int(rng.choice(len(x), p=p))


def _quantity_ab(params: np.ndarray):
    raw = np.nan_to_num(np.asarray(params, dtype=np.float64), nan=0.0,
                         posinf=1e12, neginf=-1e12)
    ab = np.logaddexp(0.0, raw) + 1.0  # softplus + 1
    excess = ab - 1.0
    ab = excess / (np.abs(excess) / (QUANTITY_AB_MAX - 1.0) + 1.0) + 1.0
    return float(ab[0]), float(ab[1])


@dataclass
class Choice:
    action: int
    player_slot: int  # -1 unused
    tile_region: int  # -1 unused; global GW_MAX-strided /8 region index
    unit_index: int   # -1 unused
    build_type: int   # -1 unused
    nuke_type: int    # -1 unused
    quantity_frac: float  # -1 unused

    @property
    def action_name(self) -> str:
        from .config import ACTIONS
        return ACTIONS[self.action]


def sample_choice(logits: dict, bundle, rng: np.random.Generator,
                  greedy: bool = False) -> Choice:
    """logits keys: action, player, unit, tile_coarse, tile_fine, build,
    nuke, quantity, value (raw head outputs; action/build/nuke already
    legal-masked inside the ONNX graph, player/unit masked here per
    policy.rs)."""
    a = _sample(rng, logits["action"], greedy)
    name = Choice(a, -1, -1, -1, -1, -1, -1.0).action_name

    pmask = bundle.legal_ptarget[a]
    player_logits = np.asarray(logits["player"], float) + (pmask - 1.0) * (-MASKED_NEG)
    player = _sample(rng, player_logits, greedy)

    umask_row = bundle.legal_utarget[a]
    unit_mask = umask_row if umask_row.any() else bundle.umask
    unit_logits = np.asarray(logits["unit"], float) + (unit_mask - 1.0) * (-MASKED_NEG)
    unit = _sample(rng, unit_logits, greedy)

    build = _sample(rng, logits["build"], greedy)
    nuke = _sample(rng, logits["nuke"], greedy)

    alpha, beta = _quantity_ab(logits["quantity"])
    if greedy:
        q = alpha / (alpha + beta)
    else:
        q = float(rng.beta(max(alpha, 1e-3), max(beta, 1e-3)))
    q = min(max(q, 1e-4), 1.0 - 1e-4)

    # coarse tile (policy.rs coarse_logits_for_action)
    base = bundle.coarse_valid * bundle.legal_tile_coarse
    refine = name in REFINE_TILE
    has_fine = 1.0 if bundle.fine_coarse.sum() > 0 else 0.0
    use_fine = 1.0 if (refine and has_fine) else 0.0
    mask = bundle.fine_coarse * use_fine + base * (1.0 - use_fine)
    coarse_logits = np.asarray(logits["tile_coarse"], float) + (mask.ravel() - 1.0) * (-MASKED_NEG)
    coarse = _sample(rng, coarse_logits, greedy)

    # fine tile within sampled coarse cell (fine_logits_for_coarse_cropped)
    cgw = bundle.cgw
    local_top_y = (coarse // cgw) * 2 - bundle.origin_y
    local_top_x = (coarse % cgw) * 2 - bundle.origin_x
    yy = np.arange(FOVEATE_SIZE)[:, None]
    xx = np.arange(FOVEATE_SIZE)[None, :]
    cell = ((yy >= local_top_y) & (yy < local_top_y + 2) &
            (xx >= local_top_x) & (xx < local_top_x + 2)).astype(np.float32)
    fmask = cell * bundle.legal_tile_fine * bundle.grid_valid_fine
    if fmask.sum() <= 0:
        fmask = bundle.legal_tile_fine * bundle.grid_valid_fine
    if fmask.sum() <= 0:
        fmask = bundle.grid_valid_fine
    fine_logits = np.asarray(logits["tile_fine"], float) + (fmask.ravel() - 1.0) * (-MASKED_NEG)
    fine = _sample(rng, fine_logits, greedy)

    fine_global = (fine // FOVEATE_SIZE + bundle.origin_y) * GW_MAX + (fine % FOVEATE_SIZE + bundle.origin_x)
    coarse_global = ((coarse // cgw) * 2) * GW_MAX + (coarse % cgw) * 2
    tile_region = int(fine_global if refine else coarse_global)

    return Choice(
        action=a,
        player_slot=int(player) if name in NEEDS_PLAYER else -1,
        tile_region=tile_region if name in NEEDS_TILE else -1,
        unit_index=int(unit) if name in NEEDS_UNIT else -1,
        build_type=int(build) if name == "build" else -1,
        nuke_type=int(nuke) if name == "launch_nuke" else -1,
        quantity_frac=float(q) if name in NEEDS_QUANTITY else -1.0,
    )


class _Translator:
    def __init__(self, bundle):
        t = bundle.tiles
        self.bundle = bundle
        self.width = t.width
        self.hr, self.wr = t.hr, t.wr
        self.gw = bundle.gw
        self.passable = (t.land == 1) & (t.mag < 31)
        self.shore = t.shore == 1
        self.owners = t.owners_raw
        self.land = t.land

    def region_tile(self, region: int, valid: np.ndarray, span: int, rng) -> int | None:
        # Upstream uses stride=max(GW_MAX, gw); policy tile ids are encoded
        # with fixed GW_MAX stride (policy.rs fine_local_to_global), which
        # only coincides when gw<=GW_MAX (all training maps). Our pinned
        # engine's World map is 258 cells wide at /8, where max() decodes
        # the wrong region; fixed GW_MAX matches the encoding. Deviation
        # documented in README.
        stride = GW_MAX
        gy, gx = region // stride, region % stride
        if gy < 0 or gx < 0 or gy >= self.bundle.gh or gx >= self.bundle.gw:
            return None
        y0, y1 = gy * REGION, min((gy + span) * REGION, self.hr)
        x0, x1 = gx * REGION, min((gx + span) * REGION, self.wr)
        sub = valid[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub)
        if len(ys) == 0:
            return None
        k = int(rng.integers(len(ys)))
        return int((y0 + ys[k]) * self.width + (x0 + xs[k]))

    def spawn_tile(self, region, rng):
        return self.region_tile(region, self.passable & (self.owners == 0), 1, rng)

    def boat_tile(self, region, rng):
        b = self.bundle
        valid = self.owners != b.me_small
        for al in b.alliances_raw:
            pa, pb = int(al[0]), int(al[1])
            ally = pb if pa == b.me_small else pa if pb == b.me_small else None
            if ally is not None:
                valid = valid & (self.owners != ally)
        shore_valid = valid & self.passable & self.shore
        plain = valid & self.passable
        return self.region_tile(region, shore_valid, 2, rng) or self.region_tile(region, plain, 2, rng)

    def build_tile(self, region, unit, rng):
        if unit == "Warship":
            return self.region_tile(region, self.land == 0, 1, rng)
        valid = self.passable & (self.owners == self.bundle.me_small)
        if unit == "Port":
            valid = valid & self.shore
        return self.region_tile(region, valid, 1, rng)

    def nuke_tile(self, region, rng):
        return self.region_tile(region, self.passable, 2, rng)

    def move_warship_tile(self, region, rng):
        return self.region_tile(region, self.land == 0, 2, rng)

    def region_center(self, region):
        stride = GW_MAX  # see region_tile note
        gy, gx = region // stride, region % stride
        return gy * REGION + REGION // 2, gx * REGION + REGION // 2

    def nearest_own_unit(self, region, ids):
        cy, cx = self.region_center(region)
        best, bestd = None, None
        ids = set(int(x) for x in ids)
        for u in self.bundle.units_raw:
            if int(u["owner"]) != self.bundle.me_small or int(u.get("uid", -2)) not in ids:
                continue
            d = (int(u["y"]) - cy) ** 2 + (int(u["x"]) - cx) ** 2
            if bestd is None or d < bestd:
                best, bestd = u, d
        return best


def _resolve_unit(choice: Choice, bundle, tr: _Translator, ids):
    if choice.unit_index >= 0 and choice.unit_index < len(bundle.unit_uids):
        uid = bundle.unit_uids[choice.unit_index]
        if uid >= 0 and uid in [int(x) for x in ids]:
            for u in bundle.units_raw:
                if int(u.get("uid", -1)) == uid:
                    return u
    if choice.tile_region >= 0:
        return tr.nearest_own_unit(choice.tile_region, ids)
    return None


def translate(choice: Choice, bundle, rng: np.random.Generator) -> list[dict]:
    """Choice -> headless-client intent dicts (translate.rs via intents.py)."""
    from openfront_client import intents as I

    tr = _Translator(bundle)
    legal = bundle.legal
    troops = legal.troops
    frac = min(max(choice.quantity_frac if choice.quantity_frac >= 0 else 0.25, 0.01), 1.0)
    name = choice.action_name
    me = bundle.me_small

    def pid_of(slot):
        return bundle.slot_to_pid.get(slot)

    if name == "noop":
        return []
    if name == "spawn":
        t = tr.spawn_tile(choice.tile_region, rng) if choice.tile_region >= 0 else None
        return [I.spawn(t)] if t is not None else []
    if name == "expand":
        return [I.attack(None, float(int(troops * frac)))]
    if name == "attack":
        pid = pid_of(choice.player_slot)
        return [I.attack(pid, float(int(troops * frac)))] if pid else []
    if name == "boat":
        t = tr.boat_tile(choice.tile_region, rng) if choice.tile_region >= 0 else None
        return [I.boat_attack(float(int(troops * frac)), t)] if t is not None else []
    if name == "build":
        if not (0 <= choice.build_type < len(BUILD_TYPES)):
            return []
        unit = BUILD_TYPES[choice.build_type]
        t = tr.build_tile(choice.tile_region, unit, rng) if choice.tile_region >= 0 else None
        return [I.build_unit(unit, t)] if t is not None else []
    if name == "launch_nuke":
        if not (0 <= choice.nuke_type < len(NUKE_TYPES)):
            return []
        t = tr.nuke_tile(choice.tile_region, rng) if choice.tile_region >= 0 else None
        if t is None:
            return []
        unit, up = NUKE_TYPES[choice.nuke_type]
        return [I.build_unit(unit, t, rocket_direction_up=up)]
    if name == "retreat":
        if not legal.attacks:
            return []
        aid = legal.attacks[-1]
        for a in bundle.attacks_raw:
            slot = bundle.lut.get(int(a["to"]), 0) if int(a.get("to") or 0) != 0 else 0
            if int(a["from"]) == me and not a.get("retreating") and slot == choice.player_slot:
                aid = str(a["aid"])  # last match wins, as upstream
        return [I.cancel_attack(aid)]
    if name == "upgrade_structure":
        u = _resolve_unit(choice, bundle, tr, legal.upgradable)
        if u is None:
            return []
        ty = u["type"] if u["type"] in (
            "City", "Port", "Defense Post", "Missile Silo", "SAM Launcher", "Factory") else "City"
        return [I.upgrade_structure(ty, int(u["uid"]))]
    if name == "move_warship":
        if not legal.warships:
            return []
        u = _resolve_unit(choice, bundle, tr, legal.warships)
        unit_ids = [int(u["uid"])] if u is not None else [int(x) for x in legal.warships]
        t = tr.move_warship_tile(choice.tile_region, rng) if choice.tile_region >= 0 else None
        return [I.move_warship(unit_ids, t)] if t is not None else []
    if name == "cancel_boat":
        u = _resolve_unit(choice, bundle, tr, legal.boats)
        return [I.cancel_boat(int(u["uid"]))] if u is not None else []
    if name == "delete_unit":
        u = _resolve_unit(choice, bundle, tr, legal.deletable)
        return [I.delete_unit(int(u["uid"]))] if u is not None else []

    pid = pid_of(choice.player_slot)
    if not pid:
        return []
    if name == "alliance_request":
        return [I.alliance_request(pid)]
    if name == "alliance_reject":
        return [I.alliance_reject(pid)]
    if name == "break_alliance":
        return [I.break_alliance(pid)]
    if name == "donate_gold":
        return [I.donate_gold(pid, float(int(legal.gold * frac)))]
    if name == "donate_troops":
        return [I.donate_troops(pid, float(int(troops * frac)))]
    if name == "embargo":
        return [I.embargo(pid, "start")]
    if name == "embargo_stop":
        return [I.embargo(pid, "stop")]
    if name == "target_player":
        return [I.target_player(pid)]
    if name == "alliance_extension":
        return [I.alliance_extension(pid)]
    return []


@dataclass
class ActionContextTracker:
    """action-outcome-v1 threading (vecenv.rs). Holds the previous
    decision's outcome floats, fed to the LSTM at the next decision."""
    prev: np.ndarray = None
    _last_commitment: tuple | None = None
    _prev_age: int = 0
    boats_before: set = None

    def __post_init__(self):
        if self.prev is None:
            self.prev = self.default_floats()

    @staticmethod
    def default_floats() -> np.ndarray:
        return np.array([-1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, 0, 0, 0],
                        dtype=np.float32)

    def reset(self):
        self.prev = self.default_floats()
        self._last_commitment = None
        self._prev_age = 0
        self.boats_before = None

    def note_boats(self, boats):
        self.boats_before = set(int(x) for x in (boats or []))

    def make_outcome(self, choice: Choice, intents: list, bundle,
                     boats_after=None, engine_wasted: int = 0) -> np.ndarray:
        """Compute next context from the decision just taken. Call BEFORE
        emitting; strategy stores result for the next observation."""
        name = choice.action_name
        if bundle.spawn_phase:
            # training: spawn steps return the dummy/default outcome
            self.prev = self.default_floats()
            self._last_commitment = None
            self._prev_age = 0
            return self.prev
        emitted = len(intents)
        success = (name == "noop") or (emitted > engine_wasted)
        wasted = (engine_wasted > 0) or (emitted == 0 and name not in ("noop", "spawn"))

        target_kind, target_identity = 0, -1
        player_actions = {"attack", "embargo", "embargo_stop", "alliance_request",
                          "break_alliance", "donate_gold", "donate_troops"}
        if name in player_actions and emitted:
            sid = bundle.slot_to_small.get(choice.player_slot)
            if sid is not None:
                target_kind, target_identity = 1, int(sid)
        elif name == "retreat" and emitted:
            aid = intents[0].get("attackID")
            for a in bundle.attacks_raw:
                if str(a.get("aid")) == str(aid) and int(a.get("to") or 0) != 0:
                    target_kind, target_identity = 1, int(a["to"])
                    break
        elif name == "boat" and emitted:
            before = self.boats_before or set()
            after = set(int(x) for x in (boats_after or []))
            new = after - before
            if len(new) == 1:
                target_kind, target_identity = 2, int(next(iter(new)))
        elif name == "cancel_boat" and emitted:
            target_kind, target_identity = 2, int(intents[0].get("unitID", -1))

        if choice.tile_region >= 0:
            gy, gx = choice.tile_region // GW_MAX, choice.tile_region % GW_MAX
            ty = (gy + 0.5) / max(1, bundle.gh)
            tx = (gx + 0.5) / max(1, bundle.gw)
        else:
            ty = tx = -1.0

        qbits = struct.pack("<f", float(choice.quantity_frac)).hex()
        commitment = (choice.action, choice.player_slot, choice.tile_region,
                      choice.build_type, choice.nuke_type, qbits)
        age = (self._prev_age + 1) if commitment == self._last_commitment else 0
        self._last_commitment = commitment
        self._prev_age = age

        self.prev = np.array([
            float(choice.action), float(choice.player_slot), float(choice.tile_region),
            float(choice.build_type), float(choice.nuke_type),
            1.0 if success else 0.0, 1.0 if wasted else 0.0,
            float(target_identity), float(ty), float(tx),
            float(choice.quantity_frac), float(age), 1.0, float(target_kind),
        ], dtype=np.float32)
        return self.prev
