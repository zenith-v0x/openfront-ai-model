"""ONNXPolicyStrategy: drop-in Strategy (headless client strategy.py protocol)
backed by the exported ppo_v11 recurrent policy.

Cadence: one model decision per DECISION_TICKS game ticks (15), matching the
training curriculum (ofcore curriculum.rs). LSTM state (packed [h|c], 1024)
and the action-outcome-v1 context are threaded across decisions; both reset
on episode start (first decision / tick regression). The context outcome of
decision t is finalized at decision t+1, when the next observation reveals
newly created transports (vecenv.rs churn_action boat identity); its
success/wasted fields use engine_wasted=0 because the live sidecar does not
replicate upstream's count_wasted -- only the empty-intent part of their
formula is reproduced (documented approximation).

Spawn: during spawn phase the legal mask forces SPAWN. If 8 consecutive
decisions emit no spawn intent, fall back to the headless client's
pick_spawn (their trainer likewise force-spawns after 8 spawn steps).
"""
from __future__ import annotations

import logging
import random

import numpy as np

from .config import DECISION_TICKS, RECURRENT_STATE
from .obs import _num
from .decode import ActionContextTracker, translate
from .obs import build_obs

log = logging.getLogger("openfront_ai.strategy")


class RecurrentState:
    """Packed LSTM [h|c] threading with episode reset (recurrent.rs)."""

    def __init__(self):
        self.state = np.zeros(RECURRENT_STATE, np.float32)
        self.started = False

    def reset(self):
        self.state[:] = 0
        self.started = False

    def consume(self, state_out: np.ndarray):
        self.state = np.asarray(state_out, np.float32).copy()
        self.started = True


class ONNXPolicyStrategy:
    name = "onnx-ai"
    wants_rl_obs = True  # runner hook: attach sidecar rl_obs to State

    def __init__(self, model_dir=None, model_id=None, ae_model_id=None,
                 seed=0, greedy=False, decision_ticks=DECISION_TICKS,
                 providers=None, runtime=None):
        from .download import resolve_onnx_dir

        self.rl_obs_every_ticks = int(decision_ticks)
        self.greedy = bool(greedy)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        if runtime is not None:
            self.runtime = runtime
        else:
            from .runtime import OnnxPolicy
            self.runtime = OnnxPolicy(
                resolve_onnx_dir(model_path=model_dir, model_id=model_id,
                                 ae_model_id=ae_model_id),
                providers=providers)
        self.recurrent = RecurrentState()
        self.tracker = ActionContextTracker()
        self._pending = None  # (choice, intents, spawn_phase, boats_before)
        self._last_tick = -1
        self._spawn_failures = 0
        self.last_choice = None
        self.last_action_probs = None
        self.last_value = None
        self.decisions = 0

    def reset_episode(self):
        self.recurrent.reset()
        self.tracker.reset()
        self._pending = None
        self._spawn_failures = 0

    def _finalize_pending(self, boats_after):
        if self._pending is None:
            return
        choice, intents, bundle = self._pending
        self.tracker.make_outcome(choice, intents, bundle, boats_after=boats_after)
        self._pending = None

    def _fallback_spawn(self, state):
        from openfront_client.strategy import pick_spawn
        cand = pick_spawn(state, random.Random(self.seed + state.tick), [])
        if cand is None:
            return []
        from openfront_client import intents as I
        return [I.spawn(int(cand["tile"]))]

    def decide(self, state) -> list[dict]:
        if state.winner:
            return []
        if state.tick < self._last_tick:
            self.reset_episode()
        self._last_tick = state.tick
        rl = getattr(state, "rl_obs", None)
        if rl is None:
            # degraded: no engine obs (blind/no sidecar). Spawn if possible.
            if not state.spawned:
                return self._fallback_spawn(state)
            return []
        if state.tick % self.rl_obs_every_ticks != 0:
            return []
        bundle = None
        try:
            bundle = build_obs(rl, ae_encode=self.runtime.encode_ae)
        except Exception:
            log.exception("obs build failed at tick %s; no-op", state.tick)
            return []
        self._finalize_pending(bundle.legal.boats)
        self.tracker.note_boats(bundle.legal.boats)
        is_first = not self.recurrent.started
        choice, _logits, state_out, probs = self.runtime.act(
            bundle, self.tracker.prev, self.recurrent.state,
            reset=is_first, rng=self.rng, greedy=self.greedy)
        self.recurrent.consume(state_out)
        self.last_choice = choice
        self.last_action_probs = probs
        self.decisions += 1
        intents = translate(choice, bundle, self.rng)
        already_spawned = False
        if bundle.spawn_phase:
            # Multiplayer spawn phase outlasts our own spawn (training's
            # singleplayer phase ends on spawn). Re-emitted spawns are
            # ignored by the engine but pure spam; suppress once we own tiles.
            me_tiles = next((_num(p.get("tiles")) for p in bundle.players_raw
                            if int(p["id"]) == bundle.me_small), 0.0)
            already_spawned = me_tiles > 0
            if already_spawned:
                intents = []
        self._pending = (choice, intents, bundle)
        if bundle.spawn_phase:
            if already_spawned:
                self._spawn_failures = 0
            else:
                # Count *unspawned* decisions, not empty intents: the model
                # emits spawn intents whose tiles the engine may still
                # reject (SpawnExecution.getSpawnTiles cluster validation).
                # Mirrors training: spawn_randomly after 8 spawn steps.
                self._spawn_failures += 1
                if self._spawn_failures >= 8:
                    log.warning("spawn: %d decisions without spawning; "
                                "falling back to pick_spawn", self._spawn_failures)
                    self._pending = None
                    self.tracker.reset()
                    return self._fallback_spawn(state)
        return intents
