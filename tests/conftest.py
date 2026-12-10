"""Synthetic rl_obs fixture: 96x64 map, me=smallID 5, ally=2, enemy=9."""
from __future__ import annotations

import base64

import numpy as np
import pytest


def make_rl(spawn_phase=False, alive=True, tick=1500):
    W, H = 96, 64
    terrain = np.zeros((H, W), np.uint8)
    terrain[8:56, 8:88] = (1 << 7) | (1 << 6) | 10  # land+shore, magnitude 10
    terrain[0:4, 0:4] = (1 << 7) | 31  # impassable patch
    state = np.zeros((H, W), np.uint16)
    state[16:32, 16:40] = 5    # me
    state[16:32, 56:80] = 9    # enemy
    state[40:48, 16:24] = 2    # ally
    state[48, 48] = 7          # unknown owner id (not a player) -> slot 0
    state[20, 20] |= 1 << 14   # defense bonus
    state[24, 60] |= 1 << 13   # fallout

    def player(pid, sid, troops, gold, tiles, alive=True, team=None):
        return {"id": sid, "pid": pid, "type": "BOT", "troops": troops,
                "gold": str(gold), "tiles": tiles, "alive": alive,
                "traitor": False, "embargoes": [], "relations": [],
                "reqsIn": [], "reqsOut": [], "targets": [],
                "troopIncome": 100.0, "goldIncome": "500", "team": team,
                "doomsday": False, "doomsdayTicks": 0}

    players = [
        player("ALLY1", 2, 5000, 1000, 64),
        player("ME999", 5, 20000, 50000, 384),
        player("FOE777", 9, 9000, 2000, 384),
    ]
    players[1]["targets"] = [9]
    units = [
        {"uid": 101, "type": "City", "owner": 5, "x": 20, "y": 20, "tx": None, "ty": None,
         "samLock": False, "level": 2, "health": None, "maxHealth": None,
         "constructing": False, "cooldown": False, "station": False, "troops": 0},
        {"uid": 102, "type": "Warship", "owner": 9, "x": 60, "y": 20, "tx": None, "ty": None,
         "samLock": False, "level": 1, "health": 500, "maxHealth": 1000,
         "constructing": False, "cooldown": False, "station": False, "troops": 0},
        {"uid": 103, "type": "Transport", "owner": 5, "x": 30, "y": 24, "tx": 70, "ty": 24,
         "samLock": False, "level": 1, "health": None, "maxHealth": None,
         "constructing": False, "cooldown": False, "station": False, "troops": 4000},
        {"uid": 104, "type": "Missile Silo", "owner": 5, "x": 36, "y": 28, "tx": None, "ty": None,
         "samLock": False, "level": 1, "health": None, "maxHealth": None,
         "constructing": False, "cooldown": True, "station": False, "troops": 0},
    ]
    attacks = [
        {"aid": "atk1", "from": 5, "to": 9, "troops": 3000, "retreating": False, "srcX": 40, "srcY": 24},
        {"aid": "atk2", "from": 5, "to": 0, "troops": 1000, "retreating": True, "srcX": 24, "srcY": 30},
    ]
    legal_actions = {
        "attackable": [9], "allianceRequestable": [9], "allianceRejectable": [],
        "breakable": [2], "targetable": [9], "donatableGold": [2],
        "donatableTroops": [2], "embargoable": [9], "stopEmbargoable": [],
        "extendable": [], "buildableTypes": ["City", "Defense Post", "Atom Bomb"],
        "canBoat": True, "canExpand": True, "hasSilo": True,
        "troops": 20000, "gold": "50000", "attacks": ["atk1", "atk2"],
        "boats": [103], "warships": [], "upgradable": [101], "deletable": [101],
    }
    return {
        "tick": tick, "width": W, "height": H, "spawnPhase": spawn_phase,
        "me": 5, "alive": alive,
        "players": players, "units": units, "attacks": attacks,
        "alliances": [[2, 5, tick + 1500]],
        "doomsdayEnabled": False,
        "legal": {"spawn": spawn_phase, "actions": legal_actions if alive else {}},
        "ownersB64": base64.b64encode(state.astype("<u2").tobytes()).decode(),
        "terrainB64": base64.b64encode(terrain.tobytes()).decode(),
    }


@pytest.fixture
def rl():
    return make_rl()
