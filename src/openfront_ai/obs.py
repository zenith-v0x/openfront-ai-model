"""Observation builder: sidecar `rl_obs` dict -> policy tensors.

Faithful numpy port of the checkpoint-era upstream pipeline:
- rust/engine/src/obs.rs (entities/legality over live game state; our TS
  sidecar emits the same JSON shape, see sidecar/main.ts `rl_obs`),
- rust/ofcore/src/feat.rs @ 4096034b (featurize, make_lut/make_clut,
  local_crop, legal_tile_mask, unit tokens),
- rust/oftrain/src/engine.rs (prepare_tiles_with_ego trim/slot/pool),
- rust/oftrain/src/batch.rs (grid assembly order + /16 coarse pooling),
- rust/oftrain/src/policy.rs (foveate crop origin + crop_and_pad).

Grid channel order (99): AE latent 32 | static 6 | ego 3 | defense 1 |
transient 57. Fine grid fed to the policy is 100ch (grid99 + valid),
cropped to 48x48 around own territory (policy.rs foveate, on in training).

Bug-for-bug note: feat.rs::neighbor_border_stats indexes the full-res
owner/land/mag arrays with the /8 grid stride (gw), i.e. it samples a
scrambled top strip of the map. The trained policy consumed exactly that,
so f21..f27 here replicate the indexing literally rather than "fixing" it.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field

import numpy as np

from .config import (
    C_GRID,
    DB_CH,
    DEFENSE_BONUS_BIT,
    EGO_CH,
    FALLOUT_BIT,
    FOVEATE_SIZE,
    GW_MAX,
    IMPASSABLE_MAGNITUDE,
    IS_LAND_BIT,
    LATENT_C,
    LOCAL,
    MAG_MASK,
    MAX_SLOTS,
    MAX_UNITS,
    N_ACTIONS,
    N_BUILD,
    N_LOCAL,
    N_NUKE,
    N_SCALARS,
    N_STATIC,
    N_TRANSIENT,
    OWNER_MASK,
    P_FEAT,
    REGION,
    SHORELINE_BIT,
    TR,
    U_FEAT,
    UNIT_CLASS,
)

# action indices (feat.rs A_*)
A_NOOP, A_ATTACK, A_EXPAND, A_BOAT, A_BUILD, A_LAUNCH_NUKE = 0, 1, 2, 3, 4, 5
A_ALLIANCE_REQUEST, A_ALLIANCE_REJECT, A_BREAK_ALLIANCE = 6, 7, 8
A_DONATE_GOLD, A_DONATE_TROOPS, A_EMBARGO, A_RETREAT, A_SPAWN = 9, 10, 11, 12, 13
A_UPGRADE_STRUCTURE, A_MOVE_WARSHIP, A_CANCEL_BOAT, A_DELETE_UNIT = 14, 15, 16, 17
A_EMBARGO_STOP, A_TARGET_PLAYER, A_ALLIANCE_EXTENSION = 18, 19, 20


def log_norm(x: float) -> float:
    return math.log10(1.0 + max(0.0, float(x))) / 8.0


def _num(v, default=0.0) -> float:
    if v is None:
        return default
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def make_lut(player_small_ids) -> dict[int, int]:
    """raw smallID -> slot in [1..127] (slot+1 capped, feat.rs make_lut)."""
    lut: dict[int, int] = {}
    for slot, sid in enumerate(sorted(int(s) for s in player_small_ids)):
        lut[sid] = min(slot + 1, MAX_SLOTS - 1)
    return lut


def make_clut(lut: dict[int, int], me: int, alliances) -> np.ndarray:
    """slot -> ego class (0 neutral, 1 own, 2 ally, 3 enemy). Checkpoint-era:
    class 2 only from formal alliances (no teammate painting)."""
    clut = np.full(MAX_SLOTS, 3, dtype=np.int64)
    clut[0] = 0
    me_slot = lut.get(me, 0) if me >= 0 else 0
    for a in alliances or []:
        sa = lut.get(int(a[0]), 0)
        sb = lut.get(int(a[1]), 0)
        if sa == me_slot and sb < MAX_SLOTS:
            clut[sb] = 2
        elif sb == me_slot and sa < MAX_SLOTS:
            clut[sa] = 2
    if 0 < me_slot < MAX_SLOTS:
        clut[me_slot] = 1
    return clut


@dataclass
class Legal:
    present: bool = False
    attackable: list = field(default_factory=list)
    alliance_requestable: list = field(default_factory=list)
    alliance_rejectable: list = field(default_factory=list)
    breakable: list = field(default_factory=list)
    donatable_gold: list = field(default_factory=list)
    donatable_troops: list = field(default_factory=list)
    embargoable: list = field(default_factory=list)
    stop_embargoable: list = field(default_factory=list)
    targetable: list = field(default_factory=list)
    extendable: list = field(default_factory=list)
    can_expand: bool = False
    can_boat: bool = False
    troops: float = 0.0
    gold: float = 0.0
    build_mask: np.ndarray = field(default_factory=lambda: np.zeros(7, np.float32))
    nuke_mask: np.ndarray = field(default_factory=lambda: np.zeros(5, np.float32))
    has_silo: bool = False
    attacks: list = field(default_factory=list)  # attack id strings
    upgradable: list = field(default_factory=list)
    warships: list = field(default_factory=list)
    boats: list = field(default_factory=list)
    deletable: list = field(default_factory=list)


_NUKE_ROWS = {"Atom Bomb": (0, 1), "Hydrogen Bomb": (2, 3), "MIRV": (4,)}


def parse_legal(actions: dict | None) -> Legal:
    """feat.rs parse_legal over the sidecar legality `actions` object."""
    if not actions:
        return Legal()
    from .config import BUILD_TYPES

    build_mask = np.zeros(N_BUILD, np.float32)
    nuke_mask = np.zeros(N_NUKE, np.float32)
    for t in actions.get("buildableTypes") or []:
        if t in BUILD_TYPES:
            build_mask[BUILD_TYPES.index(t)] = 1.0
        for i in _NUKE_ROWS.get(t, ()):
            nuke_mask[i] = 1.0

    def ids(k):
        return [int(x) for x in (actions.get(k) or [])]

    return Legal(
        present=True,
        attackable=ids("attackable"),
        alliance_requestable=ids("allianceRequestable"),
        alliance_rejectable=ids("allianceRejectable"),
        breakable=ids("breakable"),
        donatable_gold=ids("donatableGold"),
        donatable_troops=ids("donatableTroops"),
        embargoable=ids("embargoable"),
        stop_embargoable=ids("stopEmbargoable"),
        targetable=ids("targetable"),
        extendable=ids("extendable"),
        can_expand=bool(actions.get("canExpand", False)),
        can_boat=bool(actions.get("canBoat", False)),
        troops=_num(actions.get("troops")),
        gold=_num(actions.get("gold")),
        build_mask=build_mask,
        nuke_mask=nuke_mask,
        has_silo=bool(actions.get("hasSilo", False)),
        attacks=[str(x) for x in (actions.get("attacks") or [])],
        upgradable=ids("upgradable"),
        warships=ids("warships"),
        boats=ids("boats"),
        deletable=ids("deletable"),
    )


@dataclass
class Tiles:
    width: int
    height: int
    hr: int
    wr: int
    owners_raw: np.ndarray      # (hr,wr) int64 smallIDs (trimmed)
    owners_slotted: np.ndarray  # (hr,wr) uint8 slots
    land: np.ndarray            # (hr,wr) uint8 0/1
    mag: np.ndarray             # (hr,wr) uint8
    shore: np.ndarray           # (hr,wr) uint8
    fallout: np.ndarray         # (hr,wr) uint8
    defense: np.ndarray         # (hr,wr) uint8


def decode_tiles(rl: dict, lut: dict[int, int]) -> Tiles:
    """engine.rs prepare_tiles trim + slot, from packed u16 state + terrain."""
    width = int(rl["width"]); height = int(rl["height"])
    hr = height - height % REGION
    wr = width - width % REGION
    state = np.frombuffer(base64.b64decode(rl["ownersB64"]), dtype="<u2")
    terrain = np.frombuffer(base64.b64decode(rl["terrainB64"]), dtype=np.uint8)
    if state.size != width * height or terrain.size != width * height:
        raise ValueError(f"tile buffers wrong size: state={state.size} terrain={terrain.size} want {width*height}")
    state = state.reshape(height, width)[:hr, :wr]
    terrain = terrain.reshape(height, width)[:hr, :wr]
    owners_raw = (state & OWNER_MASK).astype(np.int64)
    # relabel raw smallID -> slot (0 = neutral/unknown), lut capped at 127
    top = int(owners_raw.max()) if owners_raw.size else 0
    table = np.zeros(max(4096, top + 1), dtype=np.uint8)
    for sid, slot in lut.items():
        if sid < table.size:
            table[sid] = slot
    owners_slotted = table[owners_raw]
    return Tiles(
        width=width, height=height, hr=hr, wr=wr,
        owners_raw=owners_raw, owners_slotted=owners_slotted,
        land=((terrain >> IS_LAND_BIT) & 1).astype(np.uint8),
        mag=(terrain & MAG_MASK).astype(np.uint8),
        shore=((terrain >> SHORELINE_BIT) & 1).astype(np.uint8),
        fallout=((state >> FALLOUT_BIT) & 1).astype(np.uint8),
        defense=((state >> DEFENSE_BONUS_BIT) & 1).astype(np.uint8),
    )


def _pool2_max(x: np.ndarray) -> np.ndarray:
    """(C,H,W) -> (C,ceil(H/2),ceil(W/2)) max pool, batch.rs max_pool2_planes."""
    c, h, w = x.shape
    ph, pw = h % 2, w % 2
    xp = np.pad(x, ((0, 0), (0, ph), (0, pw)), constant_values=-np.inf) if (ph or pw) else x
    xp = xp.reshape(c, xp.shape[1] // 2, 2, xp.shape[2] // 2, 2)
    return xp.max(axis=(2, 4))


def _pool2_avg(x: np.ndarray) -> np.ndarray:
    """(C,H,W) -> (C,ceil(H/2),ceil(W/2)) avg pool excluding padding."""
    c, h, w = x.shape
    ph, pw = h % 2, w % 2
    xp = np.pad(x, ((0, 0), (0, ph), (0, pw))) if (ph or pw) else x
    s = xp.reshape(c, xp.shape[1] // 2, 2, xp.shape[2] // 2, 2).sum(axis=(2, 4))
    n = np.full((xp.shape[1] // 2, xp.shape[2] // 2), 4.0)
    if ph:
        n[-1, :] -= 2
    if pw:
        n[:, -1] -= 2
    if ph and pw:
        n[-1, -1] += 1
    return s / n[None]


def _pool_region_mean(x2d: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """(hr,wr) -> (gh,gw) mean over REGION blocks (hr=8*gh exactly)."""
    hr, wr = x2d.shape
    return x2d.reshape(gh, REGION, gw, REGION).mean(axis=(1, 3)).astype(np.float32)


def crop_origin(mine: np.ndarray, fine_h: int, fine_w: int):
    """policy.rs crop_origin for one sample. mine: (gh,gw) ego-own fractions."""
    gh, gw = mine.shape
    n = float(mine.sum())
    if n > 0:
        yy = np.arange(gh, dtype=np.float64)[:, None]
        xx = np.arange(gw, dtype=np.float64)[None, :]
        cy = float((yy * mine).sum()) / n
        cx = float((xx * mine).sum()) / n
    else:
        cy, cx = (gh - 1) / 2.0, (gw - 1) / 2.0
    cy = int(round(cy)); cx = int(round(cx))
    oy = min(max(cy - fine_h // 2, 0), gh - fine_h)
    ox = min(max(cx - fine_w // 2, 0), gw - fine_w)
    return oy - oy % 2, ox - ox % 2


@dataclass
class ObsBundle:
    # policy inputs (batch-less, leading dim added by runtime)
    grid_fine: np.ndarray        # (100,48,48) f32
    grid_valid_fine: np.ndarray  # (48,48) f32
    legal_tile_fine: np.ndarray  # (48,48) f32
    grid_coarse: np.ndarray      # (99,cgh,cgw) f32
    coarse_valid: np.ndarray     # (cgh,cgw) f32
    legal_tile_coarse: np.ndarray  # (cgh,cgw) f32
    fine_coarse: np.ndarray      # (cgh,cgw) f32, legal fine cells projected to coarse
    local: np.ndarray            # (5,64,64) f32
    players: np.ndarray          # (128,28) f32
    pmask: np.ndarray            # (128,) f32
    units: np.ndarray            # (32,12) f32
    umask: np.ndarray            # (32,) f32
    legal_utarget: np.ndarray    # (21,32) f32
    scalars: np.ndarray          # (11,) f32
    legal_actions: np.ndarray    # (21,) f32
    legal_ptarget: np.ndarray    # (21,128) f32
    legal_build: np.ndarray      # (7,) f32
    legal_nuke: np.ndarray       # (5,) f32
    # metadata for decoder / translator
    tiles: Tiles
    lut: dict
    slot_to_small: dict
    slot_to_pid: dict
    me_small: int
    me_slot: int
    unit_uids: list
    origin_y: int
    origin_x: int
    gh: int
    gw: int
    cgh: int
    cgw: int
    tick: int
    spawn_phase: bool
    alive: bool
    legal: Legal
    players_raw: list
    units_raw: list
    attacks_raw: list
    alliances_raw: list


def build_obs(rl: dict, ae_encode=None) -> ObsBundle:
    """ae_encode(owners_slotted uint8 (hr,wr), terrain f32 (3,hr,wr)) ->
    (z_fine f32 (32,gh,gw), z_coarse f32 (32,cgh,cgw)). None -> zero latents
    (shape tests / offline plumbing checks only)."""
    players_raw = rl.get("players") or []
    units_raw = rl.get("units") or []
    attacks_raw = rl.get("attacks") or []
    alliances_raw = rl.get("alliances") or []
    legal = parse_legal((rl.get("legal") or {}).get("actions") if isinstance(rl.get("legal"), dict) else rl.get("legal"))
    tick = int(rl.get("tick") or 0)
    spawn_phase = bool(rl.get("spawnPhase", False))
    alive = bool(rl.get("alive", False))
    me = int(rl.get("me", -1))

    lut = make_lut([p["id"] for p in players_raw])
    slot_of = lambda sid: lut.get(int(sid), 0)  # noqa: E731
    me_slot = slot_of(me) if me >= 0 else 0
    clut = make_clut(lut, me, alliances_raw)

    tiles = decode_tiles(rl, lut)
    hr, wr = tiles.hr, tiles.wr
    gh, gw = hr // REGION, wr // REGION
    plane = gh * gw

    # --- ego + defense pooling at /8 (engine.rs prepare_tiles_with_ego) ---
    cls_grid = clut[tiles.owners_slotted]  # (hr,wr) ego class per tile
    ego = np.stack([
        _pool_region_mean((cls_grid == c + 1).astype(np.float32), gh, gw)
        for c in range(3)
    ]).astype(np.float32)  # own, ally, enemy (feat.rs pool_ego_db order)
    db = _pool_region_mean(tiles.defense.astype(np.float32), gh, gw)[None].astype(np.float32)

    # --- static + transient planes (feat.rs featurize unit/attack loops) ---
    stat = np.zeros((N_STATIC, gh, gw), np.float32)
    transient = np.zeros((N_TRANSIENT, gh, gw), np.float32)
    parsed_units = []
    for u in units_raw:
        cls = UNIT_CLASS.get(u.get("type"))
        if cls is None:
            continue
        tx, ty = u.get("tx"), u.get("ty")
        parsed_units.append({
            "class": cls, "owner": int(u["owner"]), "uid": int(u.get("uid", -1)),
            "x": int(u["x"]), "y": int(u["y"]),
            "gx": int(u["x"]) // REGION, "gy": int(u["y"]) // REGION,
            "tx": tx, "ty": ty,
            "tgx": (int(_num(tx)) // REGION) if tx is not None else -1,
            "tgy": (int(_num(ty)) // REGION) if ty is not None else -1,
            "has_target": tx is not None,
            "constructing": bool(u.get("constructing", False)),
            "level": _num(u.get("level")) or 1.0,
            "health": (None if u.get("health") is None else _num(u.get("health"))),
            "max_health": (None if u.get("maxHealth") is None else _num(u.get("maxHealth"))),
            "troops": _num(u.get("troops")),
            "sam_lock": bool(u.get("samLock", False)),
            "cooldown": bool(u.get("cooldown", False)),
            "station": bool(u.get("station", False)),
        })
    for u in parsed_units:
        if not (0 <= u["gy"] < gh and 0 <= u["gx"] < gw):
            continue
        at = (u["gy"], u["gx"])
        c = int(clut[min(slot_of(u["owner"]), MAX_SLOTS - 1)])
        oc = (c - 1) if c != 0 else 2
        if u["class"] < N_STATIC and not u["constructing"]:
            v = min(u["level"] / 10.0, 1.0)
            if v > stat[u["class"], at[0], at[1]]:
                stat[u["class"], at[0], at[1]] = v
        tok = u["has_target"] and 0 <= u["tgy"] < gh and 0 <= u["tgx"] < gw
        tat = (u["tgy"], u["tgx"]) if tok else None
        k = u["class"]
        if k == 6:  # Warship: health fraction
            hf = (u["health"] / u["max_health"]) if (u["health"] is not None and u["max_health"] not in (None, 0)) else 1.0
            idx = TR["warship"] + oc
            transient[idx, at[0], at[1]] = max(transient[idx, at[0], at[1]], hf)
        elif k == 7:  # Transport
            idx = TR["transport"] + oc
            transient[idx, at[0], at[1]] = max(transient[idx, at[0], at[1]], log_norm(u["troops"]))
            if tok:
                transient[TR["transport_dest"] + oc, tat[0], tat[1]] = 1.0
        elif k == 8:  # Trade Ship
            transient[TR["trade"] + oc, at[0], at[1]] = 1.0
            if tok:
                transient[TR["trade_dest"] + oc, tat[0], tat[1]] = 1.0
        elif k in (9, 10, 11):  # nukes
            transient[TR["nuke"] + oc, at[0], at[1]] = 1.0
            if tok:
                transient[TR["nuke_impact"] + oc, tat[0], tat[1]] = 1.0
            if u["sam_lock"]:
                transient[TR["nuke_samlock"] + oc, at[0], at[1]] = 1.0
        elif k == 12:
            transient[TR["sam_missile"] + oc, at[0], at[1]] = 1.0
            if tok:
                transient[TR["sam_missile_impact"] + oc, tat[0], tat[1]] = 1.0
        elif k == 13:
            transient[TR["mirv_warhead"] + oc, at[0], at[1]] = 1.0
            if tok:
                transient[TR["mirv_warhead_impact"] + oc, tat[0], tat[1]] = 1.0
        elif k == 14:
            idx = TR["train"] + oc
            transient[idx, at[0], at[1]] = max(transient[idx, at[0], at[1]], log_norm(u["troops"]))
        if u["constructing"]:
            transient[TR["construction"] + oc, at[0], at[1]] = 1.0
        if u["cooldown"]:
            if k == 3:
                transient[TR["silo_cooldown"] + oc, at[0], at[1]] = 1.0
            elif k == 4:
                transient[TR["sam_cooldown"] + oc, at[0], at[1]] = 1.0
        if u["station"]:
            transient[TR["station"] + oc, at[0], at[1]] = 1.0

    for a in attacks_raw:
        if a.get("srcX") is None or a.get("srcY") is None:
            continue
        gy = int(a["srcY"]) // REGION; gx = int(a["srcX"]) // REGION
        if not (0 <= gy < gh and 0 <= gx < gw):
            continue
        c = int(clut[min(slot_of(a["from"]), MAX_SLOTS - 1)])
        oc = (c - 1) if c != 0 else 2
        val = log_norm(_num(a.get("troops")))
        idx = TR["attack_src"] + oc
        transient[idx, gy, gx] = max(transient[idx, gy, gx], val)
        if a.get("retreating"):
            idx = TR["attack_retreat"] + oc
            transient[idx, gy, gx] = max(transient[idx, gy, gx], val)

    # --- player features (checkpoint-era 28 cols) ---
    allies_slots = set()
    ally_expiry = {}
    for al in alliances_raw:
        sa, sb = slot_of(al[0]), slot_of(al[1])
        if sa == me_slot:
            allies_slots.add(sb); ally_expiry[sb] = int(al[2]) if len(al) > 2 else 0
        elif sb == me_slot:
            allies_slots.add(sa); ally_expiry[sa] = int(al[2]) if len(al) > 2 else 0

    atk_between: dict[int, float] = {}
    out_troops: dict[int, float] = {}
    in_troops: dict[int, float] = {}
    atk_total: dict[int, int] = {}
    atk_retreating: dict[int, int] = {}
    for a in attacks_raw:
        sa = slot_of(a["from"])
        sb = slot_of(a["to"]) if int(a.get("to") or 0) != 0 else 0
        t = _num(a.get("troops"))
        if sa == me_slot:
            atk_between[sb] = atk_between.get(sb, 0.0) + t
        elif sb == me_slot:
            atk_between[sa] = atk_between.get(sa, 0.0) - t
        out_troops[sa] = out_troops.get(sa, 0.0) + t
        if sb != 0:
            in_troops[sb] = in_troops.get(sb, 0.0) + t
        atk_total[sa] = atk_total.get(sa, 0) + 1
        if a.get("retreating"):
            atk_retreating[sa] = atk_retreating.get(sa, 0) + 1

    marked = set()
    for p in players_raw:
        s = slot_of(p["id"])
        if s == me_slot or s in allies_slots:
            for t in p.get("targets") or []:
                marked.add(slot_of(t))

    # neighbor border stats -- BUG-FOR-BUG (see module docstring): flat
    # full-res arrays indexed with the /8 stride gw, over gh x gw cells.
    border_len = np.zeros(MAX_SLOTS, np.int64)
    border_land = np.zeros(MAX_SLOTS, np.float64)
    border_mag = np.zeros(MAX_SLOTS, np.float64)
    if me_slot != 0 and gh > 0 and gw > 0:
        owners_flat = tiles.owners_slotted.ravel()
        land_flat = tiles.land.ravel()
        mag_flat = tiles.mag.ravel()
        yy, xx = np.mgrid[0:gh, 0:gw]
        idx = (yy * gw + xx).ravel()
        a_col = owners_flat[idx].astype(np.int64)
        # replicate Rust neighbor reads exactly (edge reads guarded by bounds)
        touch = np.zeros(idx.shape, bool)
        m = yy.ravel() > 0
        touch[m] |= owners_flat[idx[m] - gw] == me_slot
        m = yy.ravel() + 1 < gh
        touch[m] |= owners_flat[idx[m] + gw] == me_slot
        m = xx.ravel() > 0
        touch[m] |= owners_flat[idx[m] - 1] == me_slot
        m = xx.ravel() + 1 < gw
        touch[m] |= owners_flat[idx[m] + 1] == me_slot
        sel = touch & (a_col != me_slot) & (a_col != 0) & (a_col < MAX_SLOTS)
        if sel.any():
            np.add.at(border_len, a_col[sel], 1)
            np.add.at(border_land, a_col[sel], land_flat[idx[sel]].astype(np.float64))
            np.add.at(border_mag, a_col[sel], (mag_flat[idx[sel]].astype(np.float64) >= IMPASSABLE_MAGNITUDE * 0.5).astype(np.float64))

    me_player = next((p for p in players_raw if int(p["id"]) == me), None)
    relations = {}
    if me_player:
        for pair in me_player.get("relations") or []:
            try:
                relations[int(pair[0])] = _num(pair[1])
            except Exception:
                pass

    players_feat = np.zeros((MAX_SLOTS, P_FEAT), np.float32)
    pmask = np.zeros(MAX_SLOTS, np.float32)
    n_alive = 0
    for p in players_raw:
        if p.get("alive"):
            n_alive += 1
        slot = slot_of(p["id"])
        if slot == 0 or slot >= MAX_SLOTS:
            continue
        pmask[slot] = 1.0
        atk = atk_between.get(slot, 0.0)
        n_atk = atk_total.get(slot, 0)
        blen = int(border_len[slot])
        f = players_feat[slot]
        f[0] = 1.0 if p.get("alive") else 0.0
        f[1] = log_norm(_num(p.get("troops")))
        f[2] = log_norm(_num(p.get("gold")))
        f[3] = log_norm(_num(p.get("tiles")))
        f[4] = 1.0 if p.get("traitor") else 0.0
        f[5] = 1.0 if slot in allies_slots else 0.0
        f[6] = 1.0 if any(slot_of(e) == me_slot for e in (p.get("embargoes") or [])) else 0.0
        f[7] = 1.0 if slot == me_slot else 0.0
        f[8] = log_norm(abs(atk))
        f[9] = 1.0 if atk > 0 else 0.0
        f[10] = len(p.get("reqsIn") or []) / 4.0
        f[11] = len(p.get("reqsOut") or []) / 4.0
        f[12] = log_norm(out_troops.get(slot, 0.0))
        f[13] = log_norm(in_troops.get(slot, 0.0))
        f[14] = (atk_retreating.get(slot, 0) / n_atk) if n_atk > 0 else 0.0
        f[15] = min(max((ally_expiry.get(slot, tick) - tick) / 3000.0, 0.0), 1.0) if slot in ally_expiry else 0.0
        f[16] = 1.0 if slot in marked else 0.0
        f[17] = log_norm(_num(p.get("troopIncome")))
        f[18] = log_norm(_num(p.get("goldIncome")))
        f[19] = 1.0 if p.get("doomsday") else 0.0  # era: doomsday bit (always 0 in RL)
        f[20] = min(max(_num(p.get("doomsdayTicks")) / 3000.0, 0.0), 1.0)
        f[21] = log_norm(float(blen))
        f[22] = (border_land[slot] / blen) if blen > 0 else 0.0
        f[23] = (1.0 - border_land[slot] / blen) if blen > 0 else 0.0
        f[24] = (border_mag[slot] / blen) if blen > 0 else 0.0
        f[25] = min(max(relations.get(int(p["id"]), 0.0), -1.0), 1.0)
        f[26] = 1.0 if any(slot_of(t) == me_slot for t in (p.get("targets") or [])) else 0.0
        f[27] = 1.0 if blen > 0 else 0.0

    # --- unit tokens (feat.rs build_unit_tokens) ---
    units_feat = np.zeros((MAX_UNITS, U_FEAT), np.float32)
    umask = np.zeros(MAX_UNITS, np.float32)
    unit_uids = [-1] * MAX_UNITS
    legal_utarget = np.zeros((N_ACTIONS, MAX_UNITS), np.float32)
    cand = [u for u in parsed_units if u["owner"] == me]
    cand += [u for u in parsed_units if u["owner"] != me]
    cand = cand[:MAX_UNITS]
    up_set = set(legal.upgradable); del_set = set(legal.deletable)
    boat_set = set(legal.boats); war_set = set(legal.warships)
    for i, u in enumerate(cand):
        uid = max(0, u["uid"])
        umask[i] = 1.0
        unit_uids[i] = u["uid"]
        slot = min(slot_of(u["owner"]), MAX_SLOTS - 1)
        c = int(clut[slot])
        oc = float(c - 1) if c != 0 else 2.0
        hf = (u["health"] / u["max_health"]) if (u["health"] is not None and u["max_health"] not in (None, 0)) else 1.0
        can_up = 1.0 if uid in up_set else 0.0
        can_del = 1.0 if uid in del_set else 0.0
        can_boat = 1.0 if uid in boat_set else 0.0
        can_war = 1.0 if uid in war_set else 0.0
        f = units_feat[i]
        f[0] = u["class"] / 16.0
        f[1] = oc / 2.0
        f[2] = min(u["level"] / 10.0, 1.0)
        f[3] = hf
        f[4] = 1.0 if u["cooldown"] else 0.0
        f[5] = 1.0 if u["constructing"] else 0.0
        f[6] = min(max(u["y"] / max(1, gh * REGION), 0.0), 1.0)
        f[7] = min(max(u["x"] / max(1, gw * REGION), 0.0), 1.0)
        f[8] = log_norm(u["troops"])
        f[9] = can_up
        f[10] = can_del
        f[11] = min(can_boat + can_war, 1.0)
        if can_up > 0.5:
            legal_utarget[A_UPGRADE_STRUCTURE, i] = 1.0
        if can_del > 0.5:
            legal_utarget[A_DELETE_UNIT, i] = 1.0
        if can_boat > 0.5:
            legal_utarget[A_CANCEL_BOAT, i] = 1.0
        if can_war > 0.5:
            legal_utarget[A_MOVE_WARSHIP, i] = 1.0

    # --- scalars (era 11; [10] = doomsday_enabled, always false from sidecar) ---
    scalars = np.array([
        tick / 15000.0,
        1.0 if spawn_phase else 0.0,
        1.0 if alive else 0.0,
        log_norm(legal.troops),
        log_norm(legal.gold),
        n_alive / 128.0,
        len(legal.attacks) / 8.0,
        me_slot / MAX_SLOTS,
        log_norm(_num(me_player.get("troopIncome")) if me_player else 0.0),
        log_norm(_num(me_player.get("goldIncome")) if me_player else 0.0),
        1.0 if rl.get("doomsdayEnabled") else 0.0,
    ], dtype=np.float32)
    assert scalars.shape == (N_SCALARS,)

    # --- action masks (era spawn block) ---
    act = np.zeros(N_ACTIONS, np.float32)
    ptarget = np.zeros((N_ACTIONS, MAX_SLOTS), np.float32)
    if spawn_phase:
        act[A_SPAWN] = 1.0
    else:
        act[A_NOOP] = 1.0
    if alive and legal.present and not spawn_phase:
        def fill(action, ids):
            if ids:
                act[action] = 1.0
                for pid_ in ids:
                    s = slot_of(pid_)
                    if s < MAX_SLOTS:
                        ptarget[action, s] = 1.0
        fill(A_ATTACK, legal.attackable)
        fill(A_ALLIANCE_REQUEST, legal.alliance_requestable)
        fill(A_ALLIANCE_REJECT, legal.alliance_rejectable)
        fill(A_BREAK_ALLIANCE, legal.breakable)
        fill(A_DONATE_GOLD, legal.donatable_gold)
        fill(A_DONATE_TROOPS, legal.donatable_troops)
        fill(A_EMBARGO, legal.embargoable)
        fill(A_EMBARGO_STOP, legal.stop_embargoable)
        fill(A_TARGET_PLAYER, legal.targetable)
        fill(A_ALLIANCE_EXTENSION, legal.extendable)
        act[A_EXPAND] = 1.0 if legal.can_expand else 0.0
        act[A_BOAT] = 1.0 if (legal.can_boat and legal.troops > 100.0) else 0.0
        act[A_BUILD] = 1.0 if legal.build_mask.any() else 0.0
        act[A_LAUNCH_NUKE] = 1.0 if (legal.nuke_mask.any() and legal.has_silo) else 0.0
        if legal.attacks:
            act[A_RETREAT] = 1.0
            for a in attacks_raw:
                if me >= 0 and int(a["from"]) == me:
                    s = slot_of(a["to"]) if int(a.get("to") or 0) != 0 else 0
                    if s < MAX_SLOTS:
                        ptarget[A_RETREAT, s] = 1.0
        act[A_UPGRADE_STRUCTURE] = 1.0 if legal.upgradable else 0.0
        act[A_MOVE_WARSHIP] = 1.0 if legal.warships else 0.0
        act[A_CANCEL_BOAT] = 1.0 if legal.boats else 0.0
        act[A_DELETE_UNIT] = 1.0 if legal.deletable else 0.0
    if alive and legal.present:
        legal_build, legal_nuke = legal.build_mask.copy(), legal.nuke_mask.copy()
    else:
        legal_build = np.zeros(N_BUILD, np.float32)
        legal_nuke = np.zeros(N_NUKE, np.float32)

    # --- legal tile mask (feat.rs legal_tile_mask) ---
    if not spawn_phase:
        legal_tile = np.ones((gh, gw), np.float32)
    else:
        ok = (tiles.land == 1) & (tiles.mag < IMPASSABLE_MAGNITUDE) & (tiles.owners_slotted == 0)
        legal_tile = ok.reshape(gh, REGION, gw, REGION).any(axis=(1, 3)).astype(np.float32)

    # --- AE latents + grid assembly (batch.rs) ---
    terrain3 = np.stack([
        tiles.land.astype(np.float32),
        tiles.mag.astype(np.float32) / 31.0,
        tiles.fallout.astype(np.float32),
    ])
    cgh, cgw = (gh + 1) // 2, (gw + 1) // 2
    if ae_encode is not None:
        z_fine, z_coarse = ae_encode(tiles.owners_slotted, terrain3)
        z_fine = np.asarray(z_fine, dtype=np.float32)
        z_coarse = np.asarray(z_coarse, dtype=np.float32)
        if z_fine.shape != (LATENT_C, gh, gw):
            raise ValueError(f"fine AE latent shape {z_fine.shape}, want {(LATENT_C, gh, gw)}")
        if z_coarse.shape != (LATENT_C, cgh, cgw):
            raise ValueError(f"coarse AE latent shape {z_coarse.shape}, want {(LATENT_C, cgh, cgw)}")
    else:
        z_fine = np.zeros((LATENT_C, gh, gw), np.float32)
        z_coarse = np.zeros((LATENT_C, cgh, cgw), np.float32)
    grid99 = np.concatenate([z_fine, stat, ego, db, transient], axis=0).astype(np.float32)
    assert grid99.shape == (C_GRID, gh, gw), grid99.shape
    grid_coarse = np.concatenate([
        z_coarse, _pool2_max(stat), _pool2_avg(ego), _pool2_avg(db), _pool2_max(transient),
    ], axis=0).astype(np.float32)
    assert grid_coarse.shape == (C_GRID, cgh, cgw), grid_coarse.shape

    # --- local crop (feat.rs local_crop_at_with_defense) ---
    own_mask = cls_grid == 1
    if own_mask.any():
        ys, xs = np.nonzero(own_mask)
        cy, cx = float(ys.mean()), float(xs.mean())
    else:
        cy, cx = hr / 2.0, wr / 2.0
    y0 = int(round(cy - LOCAL / 2.0)); x0 = int(round(cx - LOCAL / 2.0))
    y0 = max(0, min(y0, max(0, hr - LOCAL))); x0 = max(0, min(x0, max(0, wr - LOCAL)))
    local = np.zeros((N_LOCAL, LOCAL, LOCAL), np.float32)
    ys = np.clip(y0 + np.arange(LOCAL), 0, hr - 1)
    xs = np.clip(x0 + np.arange(LOCAL), 0, wr - 1)
    crop_cls = cls_grid[np.ix_(ys, xs)]
    local[0] = crop_cls == 1
    local[1] = crop_cls == 2
    local[2] = crop_cls == 3
    local[3] = tiles.land[np.ix_(ys, xs)]
    local[4] = tiles.defense[np.ix_(ys, xs)]

    # --- foveation (policy.rs: fine crop 48x48 on ego-own channel) ---
    fine_h = max(min(FOVEATE_SIZE, gh), 2); fine_h -= fine_h % 2
    fine_w = max(min(FOVEATE_SIZE, gw), 2); fine_w -= fine_w % 2
    origin_y, origin_x = crop_origin(ego[0].astype(np.float64), fine_h, fine_w)

    def crop_pad(x2d_or_3d):
        if x2d_or_3d.ndim == 2:
            x2d_or_3d = x2d_or_3d[None]
        c = x2d_or_3d.shape[0]
        out = np.zeros((c, FOVEATE_SIZE, FOVEATE_SIZE), np.float32)
        h = min(fine_h, FOVEATE_SIZE); w = min(fine_w, FOVEATE_SIZE)
        out[:, :h, :w] = x2d_or_3d[:, origin_y:origin_y + h, origin_x:origin_x + w]
        return out

    grid_cropped = crop_pad(grid99)
    valid_fine_full = np.ones((gh, gw), np.float32)
    grid_valid_fine = crop_pad(valid_fine_full)[0]
    legal_tile_fine = crop_pad(legal_tile)[0]
    grid_fine = np.concatenate([grid_cropped, grid_valid_fine[None]], axis=0).astype(np.float32)
    assert grid_fine.shape == (C_GRID + 1, FOVEATE_SIZE, FOVEATE_SIZE)

    coarse_valid = np.ones((cgh, cgw), np.float32)
    legal_tile_coarse = _pool2_max(legal_tile[None])[0]
    # fine_coarse: legal+valid fine cells that fall inside the crop window,
    # max-pooled 2x2 locally then placed at origin/2 in coarse space.
    fine_coarse = np.zeros((cgh, cgw), np.float32)
    local_coarse = _pool2_max((legal_tile_fine * grid_valid_fine)[None])[0]  # (24,24)
    oy2, ox2 = origin_y // 2, origin_x // 2
    hh = min(local_coarse.shape[0], cgh - oy2); ww = min(local_coarse.shape[1], cgw - ox2)
    if hh > 0 and ww > 0:
        fine_coarse[oy2:oy2 + hh, ox2:ox2 + ww] = local_coarse[:hh, :ww]

    slot_to_small = {v: k for k, v in lut.items()}
    slot_to_pid = {}
    for p in players_raw:
        s = slot_of(p["id"])
        if s and p.get("pid"):
            slot_to_pid[s] = str(p["pid"])

    return ObsBundle(
        grid_fine=grid_fine, grid_valid_fine=grid_valid_fine,
        legal_tile_fine=legal_tile_fine, grid_coarse=grid_coarse,
        coarse_valid=coarse_valid, legal_tile_coarse=legal_tile_coarse,
        fine_coarse=fine_coarse, local=local, players=players_feat,
        pmask=pmask, units=units_feat, umask=umask,
        legal_utarget=legal_utarget, scalars=scalars,
        legal_actions=act, legal_ptarget=ptarget,
        legal_build=legal_build, legal_nuke=legal_nuke,
        tiles=tiles, lut=lut, slot_to_small=slot_to_small, slot_to_pid=slot_to_pid,
        me_small=me, me_slot=me_slot, unit_uids=unit_uids,
        origin_y=origin_y, origin_x=origin_x, gh=gh, gw=gw, cgh=cgh, cgw=cgw,
        tick=tick, spawn_phase=spawn_phase, alive=alive, legal=legal,
        players_raw=players_raw, units_raw=units_raw,
        attacks_raw=attacks_raw, alliances_raw=alliances_raw,
    )
