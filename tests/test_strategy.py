import numpy as np
import pytest

from conftest import make_rl
from openfront_ai.config import RECURRENT_STATE
from openfront_ai.decode import Choice
from openfront_ai.strategy import ONNXPolicyStrategy, RecurrentState
from openfront_client.strategy import State


class FakeRuntime:
    def __init__(self):
        self.calls = []
        self.encode_ae = lambda owners, terrain: (
            np.zeros((32, owners.shape[0] // 8, owners.shape[1] // 8), np.float32),
            np.zeros((32, (owners.shape[0] // 8 + 1) // 2, (owners.shape[1] // 8 + 1) // 2), np.float32))

    def act(self, bundle, context, state_in, reset, rng, greedy=False):
        self.calls.append({"reset": reset, "state_in": state_in.copy(),
                           "context": context.copy()})
        ch = Choice(action=2, player_slot=-1, tile_region=-1, unit_index=-1,
                    build_type=-1, nuke_type=-1, quantity_frac=0.5)
        logits = {"action": np.zeros(21)}
        out_state = np.full(RECURRENT_STATE, 3.0, np.float32)
        return ch, logits, out_state, np.full(21, 1 / 21)


def test_recurrent_state_reset():
    rs = RecurrentState()
    assert rs.state.sum() == 0 and not rs.started
    rs.consume(np.ones(RECURRENT_STATE, np.float32))
    assert rs.started and rs.state.sum() == RECURRENT_STATE
    rs.reset()
    assert rs.state.sum() == 0 and not rs.started


def test_strategy_cadence_and_state_threading():
    fake = FakeRuntime()
    strat = ONNXPolicyStrategy(runtime=fake, seed=0)
    rl = make_rl()
    # off-cadence ticks produce nothing and do not call the model
    assert strat.decide(State(own=None, tick=7, rl_obs=rl, spawned=True)) == []
    assert fake.calls == []
    # first decision: reset requested, state zero
    out1 = strat.decide(State(own=None, tick=15, rl_obs=rl, spawned=True))
    assert len(fake.calls) == 1 and fake.calls[0]["reset"] is True
    assert out1 and out1[0]["type"] == "attack"
    # second decision: previous state threaded, context finalized from #1
    out2 = strat.decide(State(own=None, tick=30, rl_obs=rl, spawned=True))
    assert len(fake.calls) == 2 and fake.calls[1]["reset"] is False
    assert (fake.calls[1]["state_in"] == 3.0).all()
    assert fake.calls[1]["context"][0] == 2  # previous action = expand


def test_spawn_fallback_after_8_unspawned_decisions():
    strat = ONNXPolicyStrategy(runtime=FakeRuntime(), seed=0)
    rl = make_rl(spawn_phase=True)
    for p in rl["players"]:
        if p["id"] == 5:
            p["tiles"] = 0
    out = []
    for i in range(8):
        st = State(own=None, tick=15 * (i + 1), rl_obs=rl, spawned=False,
                   spawn_candidates=[{"tile": 777, "x": 3, "y": 4}], map_width=96)
        out = strat.decide(st)
    assert out == [{"type": "spawn", "tile": 777}]


def test_strategy_no_obs_fallback():
    strat = ONNXPolicyStrategy(runtime=FakeRuntime(), seed=0)
    assert strat.decide(State(own=None, tick=15, rl_obs=None, spawned=True)) == []
    st = State(own=None, tick=15, rl_obs=None, spawned=False,
               spawn_candidates=[{"tile": 123, "x": 1, "y": 1}], map_width=100)
    out = strat.decide(st)
    assert out == [{"type": "spawn", "tile": 123}]
