"""Standalone harness: real sidecar game -> rl_obs -> ONNX policy -> intents.

Modes:
- sidecar (default): boots the headless client's EngineBridge on a small
  fabricated Onion game, spawns, then drives N policy decisions through
  ONNXPolicyStrategy.decide with real State objects. Reports tensor shapes,
  finiteness, action distribution and per-decision latency.
- --obs-json: replays one recorded rl_obs dict N times (state threading
  only; the game does not advance).
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from collections import Counter

import numpy as np


def _report_bundle(bundle):
    shapes = {
        "grid_fine": bundle.grid_fine.shape, "grid_coarse": bundle.grid_coarse.shape,
        "local": bundle.local.shape, "players": bundle.players.shape,
        "units": bundle.units.shape, "scalars": bundle.scalars.shape,
        "legal_actions": bundle.legal_actions.shape,
        "legal_ptarget": bundle.legal_ptarget.shape,
    }
    finite = all(np.isfinite(getattr(bundle, k)).all() for k in shapes)
    print("obs shapes:", {k: tuple(v) for k, v in shapes.items()})
    print("obs all finite:", finite,
          "| legal actions:", [int(x) for x in np.nonzero(bundle.legal_actions)[0]],
          "| origin:", bundle.origin_y, bundle.origin_x,
          "| grid:", bundle.gh, "x", bundle.gw, "coarse:", bundle.cgh, "x", bundle.cgw)
    return finite


async def _sidecar_game(strategy, decisions: int, greedy: bool):
    from openfront_client.engine_bridge import EngineBridge
    from openfront_client.strategy import State

    me = "Ab3dEf7H"
    gsi = {
        "gameID": "aAb3dEf7H9", "lobbyCreatedAt": 1700000000000,
        "config": {"gameMap": "Onion", "difficulty": "Medium", "donateGold": False,
                   "donateTroops": False, "gameType": "Private",
                   "gameMode": "Free For All", "gameMapSize": "Normal",
                   "nations": 0, "bots": 5, "infiniteGold": False,
                   "infiniteTroops": False, "instantBuild": False,
                   "randomSpawn": False},
        "players": [{"clientID": me, "username": "AiBot", "clanTag": None, "isLobbyCreator": True}],
    }
    bridge = EngineBridge()
    await bridge.start()
    for _ in range(100):
        if bridge.ready:
            break
        await asyncio.sleep(0.1)
    await bridge.init(gsi, me)
    cand = await bridge.query("spawn_candidates", limit=400)
    spawned = False
    for i, c in enumerate(cand["candidates"][::37][:20]):
        out = await bridge.turn({"turnNumber": 1, "intents": [
            {"type": "spawn", "tile": c["tile"], "clientID": me}]})
        own = ((out.get("last") or {}).get("own") or {})
        if own.get("hasSpawned"):
            spawned = True
            break
    print("spawned:", spawned)
    actions = Counter()
    tick = 15  # align with strategy cadence (tick % 15 == 0)
    times = []
    for d in range(decisions):
        rl = await bridge.query("rl_obs", timeout=60.0)
        if d == 0:
            from .obs import build_obs
            _report_bundle(build_obs(rl, ae_encode=strategy.runtime.encode_ae))
        state = State(tick=tick, own=None, players=[], rl_obs=rl, spawned=True)
        t0 = time.time()
        intents = strategy.decide(state) or []
        times.append((time.time() - t0) * 1000)
        ch = strategy.last_choice
        if ch is not None:
            actions[ch.action_name] += 1
            top = strategy.last_action_probs.argsort()[::-1][:3]
            print(f"decision {d} tick={tick} action={ch.action_name} "
                  f"player={ch.player_slot} tile={ch.tile_region} unit={ch.unit_index} "
                  f"build={ch.build_type} nuke={ch.nuke_type} q={ch.quantity_frac:.3f} "
                  f"intents={[i['type'] for i in intents]} top3="
                  f"{[(int(i), round(float(strategy.last_action_probs[i]), 3)) for i in top]}")
        stamped = [{**it, "clientID": me} for it in intents]
        await bridge.turn({"turnNumber": tick, "intents": stamped})
        for k in range(14):
            await bridge.turn({"turnNumber": tick + 1 + k, "intents": []})
        tick += 15
    await bridge.stop()
    print("action distribution:", dict(actions))
    print(f"decide latency ms: min={min(times):.0f} median={float(np.median(times)):.0f} max={max(times):.0f}")
    return actions


def run_harness(args) -> int:
    from .runtime import OnnxPolicy
    from .strategy import ONNXPolicyStrategy

    runtime = OnnxPolicy(args.model_path)
    strategy = ONNXPolicyStrategy(runtime=runtime, seed=0, greedy=args.greedy)
    if args.obs_json:
        rl = json.loads(open(args.obs_json, encoding="utf-8").read())
        from .obs import build_obs
        from openfront_client.strategy import State
        _report_bundle(build_obs(rl, ae_encode=runtime.encode_ae))
        actions = Counter()
        for d in range(args.decisions):
            state = State(tick=d * 15, rl_obs=rl, spawned=True)
            intents = strategy.decide(state) or []
            ch = strategy.last_choice
            if ch is not None:
                actions[ch.action_name] += 1
                print(f"decision {d}: {ch.action_name} intents={[i['type'] for i in intents]}")
        print("action distribution:", dict(actions))
        return 0
    actions = asyncio.run(_sidecar_game(strategy, args.decisions, args.greedy))
    return 0 if actions else 1


def argparse_helper():  # pragma: no cover
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--obs-json", default=None)
    ap.add_argument("--decisions", type=int, default=20)
    ap.add_argument("--greedy", action="store_true")
    return ap.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_harness(argparse_helper()))
