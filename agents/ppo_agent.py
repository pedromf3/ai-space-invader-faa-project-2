"""Live PPO agent and state feature extraction for Space Invaders."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO

from agents.base_agent import BaseAgent

ACTION_IDLE = 0
ACTION_WEST = 1
ACTION_EAST = 2
ACTION_SHOOT = 3

NUM_ACTIONS = 4
MAX_DIVERS_TRACKED = 3
MAX_ENEMY_LASERS_TRACKED = 3
GRID_WIDTH = 11

OBS_DIM = (
    4
    + (MAX_DIVERS_TRACKED * 6)
    + (MAX_ENEMY_LASERS_TRACKED * 3)
    + 6
    + 1
    + (GRID_WIDTH * 2)
    + 3
)  # 63

DEFAULT_MODEL_PATH = Path("models/best/best_model.zip")
FALLBACK_MODEL_PATH = Path("models/ppo_space_invaders.zip")

_INFERENCE_CUSTOM_OBJECTS: dict[str, Any] = {
    "learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.0,
}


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
    """Converts a SpaceInvaders state dictionary into a 63-dim float32 vector in [-1, 1]."""
    width = float(state.get("width", GRID_WIDTH))
    height = float(state.get("height", 11))
    max_x = max(1.0, width - 1.0)

    player_x = float(state.get("player_x", max_x / 2.0))
    aliens = state.get("aliens", [])
    lasers = state.get("lasers", [])
    enemy_lasers = state.get("enemy_lasers", [])
    ufo = state.get("ufo")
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

    # 2. Top 3 diving aliens sorted by lowest y (3 * 6 = 18)
    divers = sorted(
        (a for a in aliens if a.get("is_diving", False)),
        key=lambda a: float(a["y"]),
    )
    for i in range(MAX_DIVERS_TRACKED):
        if i < len(divers):
            d = divers[i]
            ax = float(d["x"])
            ay = float(d["y"])
            dx = float(np.clip((ax - player_x) / max_x, -1.0, 1.0))
            dy = float(np.clip(ay / height, 0.0, 1.0))
            is_homing = 1.0 if ay > 3.0 else 0.0
            in_danger = 1.0 if abs(ax - player_x) < 0.85 else 0.0
            speed_norm = float(np.clip(float(d.get("speed_mult", 1.0)) / 1.5, 0.0, 1.0))
            hp_norm = float(np.clip(float(d.get("hp", 1.0)) / 2.0, 0.0, 1.0))
            feats.extend([dx, dy, is_homing, in_danger, speed_norm, hp_norm])
        else:
            feats.extend([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    # 3. Top 3 incoming enemy lasers sorted by lowest y (3 * 3 = 9)
    incoming = sorted(enemy_lasers, key=lambda l: float(l["y"]))
    for i in range(MAX_ENEMY_LASERS_TRACKED):
        if i < len(incoming):
            el = incoming[i]
            ex = float(el["x"])
            ey = float(el["y"])
            dx = float(np.clip((ex - player_x) / max_x, -1.0, 1.0))
            dy = float(np.clip(ey / height, 0.0, 1.0))
            in_danger = 1.0 if (abs(ex - player_x) < 0.75 and ey < 4.5) else 0.0
            feats.extend([dx, dy, in_danger])
        else:
            feats.extend([0.0, 1.0, 0.0])

    # 4. Target alien & UFO context (6)
    if aliens:
        best_target = min(aliens, key=lambda a: abs(float(a["x"]) - player_x))
        target_dx = float(np.clip((float(best_target["x"]) - player_x) / max_x, -1.0, 1.0))
        target_dy = float(np.clip(float(best_target["y"]) / height, 0.0, 1.0))
        aligned = 1.0 if any(abs(float(a["x"]) - player_x) < 0.8 for a in aliens) else 0.0
    else:
        target_dx, target_dy, aligned = 0.0, 1.0, 0.0

    if ufo and ufo.get("active", True):
        ufo_active = 1.0
        ufo_dx = float(np.clip((float(ufo["x"]) - player_x) / max_x, -1.0, 1.0))
        ufo_vx = float(np.clip(float(ufo.get("vx", 0.0)) / 4.0, -1.0, 1.0))
    else:
        ufo_active, ufo_dx, ufo_vx = 0.0, 0.0, 0.0

    feats.extend([target_dx, target_dy, aligned, ufo_active, ufo_dx, ufo_vx])

    # 5. Wave context (1)
    feats.append(min(1.0, float(state.get("wave", 1)) / 10.0))

    # 6. Column-wise alien occupancy & combined threat map (11 + 11 = 22)
    col_aliens = [0.0] * GRID_WIDTH
    col_threats = [0.0] * GRID_WIDTH
    for a in aliens:
        col = int(np.clip(round(float(a["x"])), 0, GRID_WIDTH - 1))
        col_aliens[col] += 1.0
        if a.get("is_diving", False):
            urgency = float(np.clip(1.0 - float(a["y"]) / height, 0.0, 1.0))
            if urgency > col_threats[col]:
                col_threats[col] = urgency

    for el in enemy_lasers:
        col = int(np.clip(round(float(el["x"])), 0, GRID_WIDTH - 1))
        urgency = float(np.clip(1.0 - float(el["y"]) / height, 0.0, 1.0))
        if urgency > col_threats[col]:
            col_threats[col] = urgency

    col_aliens = [min(1.0, c / 4.0) for c in col_aliens]
    feats.extend(col_aliens)
    feats.extend(col_threats)

    # 7. Global context (3)
    feats.extend([
        min(1.0, len(aliens) / 20.0),
        float(state.get("lives", 3)) / 3.0,
        min(1.0, len(lasers) / 4.0),
    ])

    return np.asarray(feats, dtype=np.float32)


def load_ppo_model(model_path: Path | str, device: str = "cpu") -> PPO:
    """Loads a saved SB3 PPO model safely for inference (ignoring training schedules)."""
    if device == "cpu":
        torch.set_num_threads(1)
    return PPO.load(str(model_path), device=device, custom_objects=_INFERENCE_CUSTOM_OBJECTS)


def _build_fast_numpy_actor(model: PPO) -> Callable[[np.ndarray], int] | None:
    """Extracts the SB3 MlpPolicy actor weights into pure NumPy for sub-millisecond inference."""
    try:
        policy = model.policy
        policy_net = policy.mlp_extractor.policy_net
        action_net = policy.action_net
        if not isinstance(action_net, nn.Linear):
            return None

        ops: list[tuple[str, Any]] = []
        for layer in policy_net:
            if isinstance(layer, nn.Linear):
                w = layer.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
                b = layer.bias.detach().cpu().numpy().astype(np.float32, copy=True)
                ops.append(("linear", (w, b)))
            elif isinstance(layer, nn.Tanh):
                ops.append(("tanh", None))
            elif isinstance(layer, nn.ReLU):
                ops.append(("relu", None))
            elif isinstance(layer, nn.ELU):
                ops.append(("elu", float(layer.alpha)))
            else:
                return None

        out_w = action_net.weight.detach().cpu().numpy().T.astype(np.float32, copy=True)
        out_b = action_net.bias.detach().cpu().numpy().astype(np.float32, copy=True)

        def _forward(obs: np.ndarray) -> int:
            x = obs
            for kind, param in ops:
                if kind == "linear":
                    w, b = param
                    x = x @ w + b
                elif kind == "tanh":
                    x = np.tanh(x)
                elif kind == "relu":
                    x = np.maximum(x, 0.0)
                elif kind == "elu":
                    x = np.where(x > 0.0, x, param * (np.exp(x) - 1.0))
            logits = x @ out_w + out_b
            return int(np.argmax(logits))

        return _forward
    except Exception:
        return None


class PPOAgent(BaseAgent):
    """Autonomous Space Invaders agent powered by a trained PPO MLP policy."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        deterministic: bool = True,
        server_uri: str = "ws://localhost:8765/ws",
    ) -> None:
        super().__init__(server_uri=server_uri)
        resolved = Path(model_path) if model_path else (
            DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else FALLBACK_MODEL_PATH
        )
        if not resolved.exists():
            raise FileNotFoundError(
                f"Trained PPO model not found at '{resolved}'. Run 'python3 -m training.train_ppo' first."
            )
        self.model = load_ppo_model(resolved, device="cpu")
        self.deterministic = deterministic
        self._fast_actor = _build_fast_numpy_actor(self.model) if deterministic else None
        self.agent_name = "PPO Agent"

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state or self.current_state.get("game_over"):
            return None

        obs = extract_features(self.current_state)
        if self._fast_actor is not None:
            action = self._fast_actor(obs)
        else:
            action_arr, _ = self.model.predict(obs, deterministic=self.deterministic)
            action = int(action_arr)
        return action_id_to_dict(action)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trained PPO Space Invaders agent")
    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default=None,
        help="Path to trained PPO .zip model (defaults to models/best/best_model.zip)",
    )
    parser.add_argument(
        "--uri",
        "-u",
        type=str,
        default="ws://localhost:8765/ws",
        help="Server WebSocket URI",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions stochastically instead of deterministically",
    )
    args = parser.parse_args()
    asyncio.run(
        PPOAgent(
            model_path=args.model,
            deterministic=not args.stochastic,
            server_uri=args.uri,
        ).run()
    )
