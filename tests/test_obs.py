import numpy as np
import pytest

from conftest import make_rl
from openfront_ai.config import ACTIONS, C_GRID, C_GRID_FINE, FOVEATE_SIZE
from openfront_ai.obs import build_obs, make_lut


def test_shapes_and_dtypes(rl):
    b = build_obs(rl)
    assert b.grid_fine.shape == (C_GRID_FINE, FOVEATE_SIZE, FOVEATE_SIZE)
    assert b.grid_fine.dtype == np.float32
    assert b.grid_coarse.shape == (C_GRID, b.cgh, b.cgw)
    assert b.players.shape == (128, 28) and b.players.dtype == np.float32
    assert b.units.shape == (32, 12)
    assert b.local.shape == (5, 64, 64)
    assert b.scalars.shape == (11,)
    assert b.legal_actions.shape == (21,)
    assert b.legal_ptarget.shape == (21, 128)
    assert b.legal_utarget.shape == (21, 32)
    assert b.legal_build.shape == (7,) and b.legal_nuke.shape == (5,)
    for name in ("grid_fine", "grid_coarse", "players", "units", "local",
                 "scalars", "legal_ptarget", "legal_utarget"):
        assert np.isfinite(getattr(b, name)).all(), name


def test_owner_relabeling(rl):
    # sorted smallIDs [2,5,9] -> slots [1,2,3]; unknown owner 7 -> 0
    lut = make_lut([9, 2, 5])
    assert lut == {2: 1, 5: 2, 9: 3}
    b = build_obs(rl)
    assert b.me_slot == 2
    assert set(np.unique(b.tiles.owners_slotted)) == {0, 1, 2, 3}
    # raw owner 5 tiles relabeled to slot 2; raw 7 (unknown) to 0
    assert (b.tiles.owners_slotted[b.tiles.owners_raw == 5] == 2).all()
    assert (b.tiles.owners_slotted[b.tiles.owners_raw == 7] == 0).all()
    assert b.slot_to_small == {1: 2, 2: 5, 3: 9}
    assert int(b.pmask.sum()) == 3


def test_player_features_key_columns(rl):
    b = build_obs(rl)
    me = b.me_slot
    assert b.players[me, 7] == 1.0          # is_me
    assert b.players[1, 5] == 1.0           # ally (smallID 2)
    assert b.players[3, 16] == 1.0          # marked by me (targets=[9])
    assert b.players[3, 0] == 1.0           # alive
    assert b.players[me, 19] == 0.0         # era doomsday bit
    assert b.players[me, 20] == 0.0
    # scalars: tick/15000, n_alive/128, me_slot/128, doomsday_enabled=0
    assert b.scalars[0] == pytest.approx(1500 / 15000.0)
    assert b.scalars[5] == pytest.approx(3 / 128.0)
    assert b.scalars[7] == pytest.approx(2 / 128.0)
    assert b.scalars[10] == 0.0


def test_static_and_transient_planes(rl):
    b = build_obs(rl)
    # grid99 not directly exposed; check via coarse pooled stat (max) and
    # fine crop (48x48 covers the whole 8x12 grid here, origin 0,0)
    # City (class0 static) level2 at tile (20,20) -> gy2,gx2, value 0.2.
    assert b.grid_fine[32, 2, 2] == pytest.approx(0.2, abs=1e-6)
    # ego own channel (38) positive over owned region, 0 over water corner
    assert b.grid_fine[38, 2, 2] > 0
    assert b.grid_fine[38, 0, 0] == 0.0
    # own transport transient at (24,30)-> gy3,gx3, channel 42+99? transient
    # starts at 42 in grid99; transport own = TR 3 -> channel 45.
    assert b.grid_fine[45, 3, 3] > 0
    # enemy warship health frac plane: TR0+2 -> grid channel 44 at (20,60)
    assert b.grid_fine[44, 2, 7] == pytest.approx(0.5, abs=1e-6)


def test_legal_masks_spawn_phase():
    b = build_obs(make_rl(spawn_phase=True))
    assert b.legal_actions[13] == 1.0  # spawn only (era layout)
    assert b.legal_actions.sum() == 1.0
    assert b.legal_tile_fine.sum() > 0


def test_legal_masks_alive():
    b = build_obs(make_rl())
    nz = set(np.nonzero(b.legal_actions)[0].tolist())
    assert {0, 1, 2, 3, 4, 5, 6, 8, 12, 14, 16, 17}.issubset(nz)
    assert 13 not in nz  # spawn not legal out of spawn phase
    assert b.legal_ptarget[1, 3] == 1.0   # attack enemy slot 3
    assert b.legal_build[0] == 1.0 and b.legal_build[1] == 0.0  # City yes, Port no
    assert b.legal_nuke[0] == 1.0          # Atom Bomb
    assert b.units[0, 9] == 1.0            # city can_upgrade token feat


def test_unit_token_order_own_first(rl):
    b = build_obs(rl)
    assert b.unit_uids[:3] == [101, 103, 104]  # own units first, insertion order
    assert b.unit_uids[3] == 102               # then enemy warship
    assert b.umask[:4].tolist() == [1.0] * 4
