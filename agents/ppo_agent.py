"""Live PPO agent that connects to the Space Invaders WebSocket server."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from agents.base_agent import BaseAgent
from agents.features import action_id_to_dict, extract_features

DEFAULT_MODEL_PATH = Path("models/best/best_model.zip")
FALLBACK_MODEL_PATH = Path("models/ppo_space_invaders.zip")


class PPOAgent(BaseAgent):
    """Autonomous Space Invaders agent powered by a trained PPO policy."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        deterministic: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        resolved = Path(model_path) if model_path else (
            DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else FALLBACK_MODEL_PATH
        )
        if not resolved.exists():
            raise FileNotFoundError(
                f"Trained PPO model not found at '{resolved}'. Run 'python3 -m training.train_ppo' first."
            )
        self.model = PPO.load(str(resolved), device="cpu")
        self.deterministic = deterministic

    async def deliberate(self) -> dict[str, Any] | None:
        if not self.current_state or self.current_state.get("game_over"):
            return None

        obs = extract_features(self.current_state)
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return action_id_to_dict(int(action))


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
    args = parser.parse_args()
    asyncio.run(PPOAgent(model_path=args.model, server_uri=args.uri).run())

