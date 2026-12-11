"""Simple scripted heuristic baseline agent for Space Invaders."""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from agents.base_agent import BaseAgent
from agents.features import (
    ACTION_EAST,
    ACTION_IDLE,
    ACTION_SHOOT,
    ACTION_WEST,
    action_id_to_dict,
)


def select_scripted_action(state: dict[str, Any]) -> int:
    """Chooses a heuristic action: dodge low divers/lasers, else align and shoot."""
    if not state or state.get("game_over"):
        return ACTION_IDLE

    width = float(state.get("width", 11))
    player_x = float(state.get("player_x", 5.0))
    aliens = state.get("aliens", [])
    enemy_lasers = state.get("enemy_lasers", [])
    valid_actions = state.get("valid_actions", [])
    can_shoot = any(a.get("action") == "shoot" for a in valid_actions)

    if not aliens:
        return ACTION_IDLE

    # 1. Dodge priority: imminent enemy laser below y = 3.5 or diving alien below y = 4.5
    threats: list[tuple[float, float]] = []
    for a in aliens:
        if a.get("is_diving", False) and float(a["y"]) < 4.5:
            dx = float(a["x"]) - player_x
            if abs(dx) < 1.2:
                threats.append((float(a["y"]), dx))
    for el in enemy_lasers:
        if float(el["y"]) < 3.5:
            dx = float(el["x"]) - player_x
            if abs(dx) < 0.85:
                threats.append((float(el["y"]), dx))

    if threats:
        threats.sort(key=lambda t: t[0])
        _, dx = threats[0]
        if dx >= 0.0:
            return ACTION_WEST if player_x > 0.0 else ACTION_EAST
        return ACTION_EAST if player_x < width - 1.0 else ACTION_WEST

    # 2. Shoot if aligned with any active alien and laser is ready
    if can_shoot and any(abs(float(a["x"]) - player_x) < 0.75 for a in aliens):
        return ACTION_SHOOT

    # 3. Otherwise move toward the horizontally closest alien
    nearest = min(aliens, key=lambda a: abs(float(a["x"]) - player_x))
    dx = float(nearest["x"]) - player_x
    if dx < -0.5 and player_x > 0.0:
        return ACTION_WEST
    if dx > 0.5 and player_x < width - 1.0:
        return ACTION_EAST

    return ACTION_SHOOT if can_shoot else ACTION_IDLE


class ScriptedAgent(BaseAgent):
    """Rule-based baseline agent for Space Invaders."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("agent_name", "Scripted Agent")
        super().__init__(*args, **kwargs)

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state or self.current_state.get("game_over"):
            return None
        action_id = select_scripted_action(self.current_state)
        return action_id_to_dict(action_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scripted heuristic baseline agent")
    parser.add_argument(
        "--uri",
        "-u",
        type=str,
        default="ws://localhost:8765/ws",
        help="Server WebSocket URI",
    )
    args = parser.parse_args()
    asyncio.run(ScriptedAgent(server_uri=args.uri).run())
