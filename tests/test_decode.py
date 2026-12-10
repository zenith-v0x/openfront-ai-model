import numpy as np
import pytest

from conftest import make_rl
from openfront_ai.config import ACTIONS, CTX_ACTION, CTX_COMMITMENT_AGE, CTX_HAD_ACTION
from openfront_ai.decode import ActionContextTracker, Choice, sample_choice, translate
from openfront_ai.obs import build_obs


def _greedy_logits(bundle, action_idx):
    a = np.full(21, -10.0); a[action_idx] = 10.0
    return {
        "action": a,
        "player": np.zeros(128), "unit": np.zeros(32),
        "tile_coarse": np.zeros(bundle.cgh * bundle.cgw),
        "tile_fine": np.zeros(48 * 48),
        "build": np.zeros(7), "nuke": np.zeros(5),
        "quantity": np.array([2.0, 0.0]), "value": np.array(0.0),
    }


def test_action_table_completeness():
    # every one of the 21 model actions translates without crashing and
    # either emits >=0 intents; unsupported would raise KeyError here.
    b = build_obs(make_rl())
    # widen legality so pointer/player actions have targets
    b.legal.warships = [102]
    rng = np.random.default_rng(0)
    for idx, name in enumerate(ACTIONS):
        ch = sample_choice(_greedy_logits(b, idx), b, rng, greedy=True)
        assert ch.action_name == name
        intents = translate(ch, b, rng)
        assert isinstance(intents, list)
        for it in intents:
            assert "type" in it


def test_gated_choice_fields():
    b = build_obs(make_rl())
    rng = np.random.default_rng(0)
    ch = sample_choice(_greedy_logits(b, 2), b, rng, greedy=True)  # expand
    assert ch.action_name == "expand"
    assert ch.tile_region == -1 and ch.player_slot == -1
    assert ch.quantity_frac > 0
    ch = sample_choice(_greedy_logits(b, 4), b, rng, greedy=True)  # build
    assert ch.build_type >= 0 and ch.tile_region >= 0 and ch.quantity_frac == -1.0


def test_context_default_and_threading():
    tr = ActionContextTracker()
    assert tr.prev[CTX_ACTION] == -1 and tr.prev[CTX_HAD_ACTION] == 0
    b = build_obs(make_rl())
    ch = Choice(action=2, player_slot=-1, tile_region=-1, unit_index=-1,
                build_type=-1, nuke_type=-1, quantity_frac=0.5)
    out1 = tr.make_outcome(ch, [{"type": "attack"}], b)
    assert out1[CTX_ACTION] == 2 and out1[CTX_HAD_ACTION] == 1
    assert out1[CTX_COMMITMENT_AGE] == 0
    out2 = tr.make_outcome(ch, [{"type": "attack"}], b)
    assert out2[CTX_COMMITMENT_AGE] == 1  # same commitment repeats


def test_context_spawn_phase_is_default():
    tr = ActionContextTracker()
    b = build_obs(make_rl(spawn_phase=True))
    ch = Choice(action=13, player_slot=-1, tile_region=0, unit_index=-1,
                build_type=-1, nuke_type=-1, quantity_frac=-1.0)
    out = tr.make_outcome(ch, [{"type": "spawn", "tile": 1}], b)
    assert out[CTX_ACTION] == -1 and out[CTX_HAD_ACTION] == 0
