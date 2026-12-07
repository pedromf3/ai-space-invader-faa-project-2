"""Shared state feature extraction for Space Invaders agents and training."""

from __future__ import annotations

from typing import Any

import numpy as np

ACTION_IDLE = 0
ACTION_WEST = 1
ACTION_EAST = 2
ACTION_SHOOT = 3

NUM_ACTIONS = 4
MAX_DIVERS_TRACKED = 3
GRID_WIDTH = 11
OBS_DIM = 4 + (MAX_DIVERS_TRACKED * 4) + 3 + (GRID_WIDTH * 2) + 3  # 44


def action_id_to_dict(action_id: int) -> dict[str, Any] | None:
    """Maps a discrete action index (0..3) to the server action dict."""
    if action_id == ACTION_WEST:
        return {"action": "move", "direction": "WEST"}
    if action_id == ACTION_EAST:
        return {"action": "move", "direction": "EAST"}
    if action_id == ACTION_SHOOT:
        return {"action": "shoot"}
    return None


def extract_features(state: dict[str, Any]) -> np.ndarray:
    """Converts a SpaceInvaders state dictionary into a fixed-size float32 vector."""
    width = float(state.get("width", GRID_WIDTH))
    height = float(state.get("height", 11))
    max_x = max(1.0, width - 1.0)

    player_x = float(state.get("player_x", max_x / 2.0))
    aliens = state.get("aliens", [])
    lasers = state.get("lasers", [])
    valid_actions = state.get("valid_actions", [])

    can_shoot = 1.0 if any(a.get("action") == "shoot" for a in valid_actions) else 0.0
    can_west = 1.0 if player_x > 0.0 else 0.0
    can_east = 1.0 if player_x < max_x else 0.0

    # 1. Player features (4)
    feats: list[float] = [
        player_x / max_x,
        can_shoot,
        can_west,
        can_east,
    ]

    # 2. Diving aliens sorted by lowest y (most urgent first) (3 * 4 = 12)
    divers = sorted(
        (a for a in aliens if a.get("is_diving", False)),
        key=lambda a: float(a["y"]),
    )
    for i in range(MAX_DIVERS_TRACKED):
        if i < len(divers):
            ax = float(divers[i]["x"])
            ay = float(divers[i]["y"])
            dx = (ax - player_x) / max_x
            dy = np.clip(ay / height, 0.0, 1.0)
            is_homing = 1.0 if ay > 3.0 else 0.0
            in_danger = 1.0 if abs(ax - player_x) < 0.85 else 0.0
            feats.extend([dx, float(dy), is_homing, in_danger])
        else:
            feats.extend([0.0, 1.0, 0.0, 0.0])

    # 3. Nearest target alien for shooting/alignment (3)
    if aliens:
        best_target = min(aliens, key=lambda a: abs(float(a["x"]) - player_x))
        target_dx = (float(best_target["x"]) - player_x) / max_x
        target_dy = float(np.clip(float(best_target["y"]) / height, 0.0, 1.0))
        aligned = 1.0 if any(abs(float(a["x"]) - player_x) < 0.8 for a in aliens) else 0.0
        feats.extend([target_dx, target_dy, aligned])
    else:
        feats.extend([0.0, 1.0, 0.0])

    # 4. Column-wise occupancy & diver danger map (11 + 11 = 22)
    col_aliens = [0.0] * GRID_WIDTH
    col_divers = [0.0] * GRID_WIDTH
    for a in aliens:
        col = int(np.clip(round(float(a["x"])), 0, GRID_WIDTH - 1))
        col_aliens[col] += 1.0
        if a.get("is_diving", False):
            urgency = float(np.clip(1.0 - float(a["y"]) / height, 0.0, 1.0))
            if urgency > col_divers[col]:
                col_divers[col] = urgency

    col_aliens = [min(1.0, c / 3.0) for c in col_aliens]
    feats.extend(col_aliens)
    feats.extend(col_divers)

    # 5. Global context (3)
    feats.extend([
        min(1.0, len(aliens) / 15.0),
        float(state.get("lives", 3)) / 3.0,
        min(1.0, len(lasers) / 4.0),
    ])

    return np.asarray(feats, dtype=np.float32)

