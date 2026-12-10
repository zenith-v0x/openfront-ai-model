"""ONNX export/session tests. Random-init export verifies the graph runs;
the real-checkpoint strict load is opt-in via env vars (weights not vendored).
"""
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="torch only needed for export test")

from openfront_ai import policy_onnx  # noqa: E402
from openfront_ai.runtime import OnnxPolicy  # noqa: E402
from openfront_ai.strategy import ONNXPolicyStrategy  # noqa: E402
from conftest import make_rl  # noqa: E402
from openfront_client.strategy import State  # noqa: E402


@pytest.fixture(scope="module")
def random_onnx(tmp_path_factory):
    out = tmp_path_factory.mktemp("onnx-random")
    policy = policy_onnx.PolicyNet().eval()
    ae8 = policy_onnx.SpatialAEEncoder(8).eval()
    ae16 = policy_onnx.SpatialAEEncoder(16).eval()
    with torch.no_grad():
        policy_onnx.export_policy(policy, out)
        policy_onnx.export_ae(ae8, out, "ae_encoder_d8.onnx")
        policy_onnx.export_ae(ae16, out, "ae_encoder_d16.onnx")
    return str(out)


def test_onnx_session_synthetic_obs(random_onnx):
    runtime = OnnxPolicy(random_onnx)
    strat = ONNXPolicyStrategy(runtime=runtime, seed=1)
    rl = make_rl()
    out = strat.decide(State(own=None, tick=15, rl_obs=rl, spawned=True))
    assert isinstance(out, list)
    assert strat.last_choice is not None
    assert np.isfinite(strat.last_action_probs).all()
    assert abs(float(strat.last_action_probs.sum()) - 1.0) < 1e-5
    # second decision threads state without crashing
    out2 = strat.decide(State(own=None, tick=30, rl_obs=rl, spawned=True))
    assert isinstance(out2, list)


def test_real_checkpoint_strict_load():
    path = os.environ.get("OPENFRONT_PPO_SAFETENSORS")
    if not path or not os.path.exists(path):
        pytest.skip("set OPENFRONT_PPO_SAFETENSORS to the ppo_v11 safetensors to run")
    pol = policy_onnx.load_policy(path)  # strict: all 133 tensors, shapes checked
    assert pol.head_action.weight.shape == (21, 768)
    assert pol.player_in.weight.shape == (160, 28)
