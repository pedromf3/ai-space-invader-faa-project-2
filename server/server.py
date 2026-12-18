__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import argparse
import asyncio
import contextlib
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from aigf import interface

from . import logic

logging.basicConfig(level=logging.INFO, format="%(asctime)s - SPACE_INVADERS - %(levelname)s - %(message)s")
logging.getLogger("websockets").setLevel(logging.WARNING)
log = logging.getLogger("space_invaders")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VIEWER_DIR = Path(__file__).resolve().parent / "viewer"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8765
DEFAULT_FPS = 30

VALID_MODES = ("human", "dummy", "ppo")
AGENT_MODULES = {
    "dummy": "agents.dummy_agent",
    "ppo": "agents.ppo_agent",
}


class SpaceInvadersGameServer(interface.GameInterface):
    """Space Invaders game server supporting browser-selected WebSocket controllers."""

    def __init__(
        self,
        seed: int | None = None,
        fps: int = DEFAULT_FPS,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
    ) -> None:
        """Creates the server.

        Args:
            seed: Seed of the game random generator; ``None`` uses system entropy.
            fps: Simulation frames per second.
            host: Bind host address.
            port: Server port used by local managed agent subprocesses.
        """
        super().__init__(is_real_time=True, fps=fps, static_dirs=[str(VIEWER_DIR)])
        self.game = logic.SpaceInvaders(fps=fps, seed=seed)
        self.host = host
        self.port = port
        self.player_id: int | None = None

        self.selected_mode: str = "human"
        self.active_agent_name: str = "None"
        self.mode_notice: str = ""
        self._agent_proc: asyncio.subprocess.Process | None = None

    def _connect_host(self) -> str:
        if self.host in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return self.host

    def _find_ppo_model(self) -> Path | None:
        for rel in ("models/best/best_model.zip", "models/ppo_space_invaders.zip"):
            candidate = PROJECT_ROOT / rel
            if candidate.exists():
                return candidate
        return None

    async def _stop_managed_agent(self) -> None:
        if self._agent_proc is None:
            return
        proc = self._agent_proc
        self._agent_proc = None
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

    def cleanup_sync(self) -> None:
        """Synchronously terminates any managed agent subprocess on shutdown."""
        if self._agent_proc is None:
            return
        proc = self._agent_proc
        self._agent_proc = None
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                proc.terminate()

    async def switch_mode(self, mode: str) -> None:
        """Switches the active controller mode and launches/stops managed WebSocket agents."""
        if mode not in VALID_MODES:
            self.mode_notice = f"Invalid mode: {mode}"
            return

        await self._stop_managed_agent()

        self.selected_mode = mode
        self.mode_notice = ""
        self.player_id = None
        self.active_agent_name = "None"
        self.state = interface.GameState.LOBBY
        self.game.reset_game()

        if mode in AGENT_MODULES:
            module_name = AGENT_MODULES[mode]
            uri = f"ws://{self._connect_host()}:{self.port}/ws"
            cmd = [sys.executable, "-m", module_name, "--uri", uri]

            if mode == "dummy" and self.game.seed is not None:
                cmd.extend(["--seed", str(self.game.seed)])
            elif mode == "ppo":
                model_path = self._find_ppo_model()
                if model_path is None:
                    self.mode_notice = (
                        "Trained PPO model not found in models/. Run 'python3 -m training.train_ppo' first."
                    )
                    log.warning(self.mode_notice)
                    return
                cmd.extend(["--model", str(model_path)])

            log.info(f"Launching managed WebSocket agent '{mode}': {' '.join(cmd)}")
            self._agent_proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(PROJECT_ROOT),
            )

    async def on_player_connect(self, player_id: int) -> None:
        log.info(f"Player {player_id} connected (mode={self.selected_mode}).")
        if self.player_id is None:
            self.player_id = player_id
            self.active_agent_name = f"Agent #{player_id}"
        else:
            log.info(f"Replacing previous player {self.player_id} with {player_id} in mode '{self.selected_mode}'.")
            self.player_id = player_id
            self.active_agent_name = f"Agent #{player_id}"

    async def on_handshake(self, player_id: int, data: dict[str, Any]) -> None:
        if self.player_id != player_id:
            return
        name = data.get("name")
        if isinstance(name, str) and name.strip():
            self.active_agent_name = name.strip()
        elif self._agent_proc is not None and self.selected_mode == "dummy":
            self.active_agent_name = "Dummy Agent"
        elif self._agent_proc is not None and self.selected_mode == "ppo":
            self.active_agent_name = "PPO Agent"
        else:
            self.active_agent_name = f"Agent #{player_id}"

        # Preserve CLI agent auto-start when an external terminal agent connects directly
        if self._agent_proc is None and data.get("source") != "browser_ui":
            self.state = interface.GameState.RUNNING

    async def on_player_disconnect(self, player_id: int) -> None:
        log.info(f"Player {player_id} disconnected.")
        if self.player_id == player_id:
            self.player_id = None
            self.active_agent_name = "None"
            self.state = interface.GameState.LOBBY
            self.game.reset_game()

    async def on_start_sim(self) -> None:
        """Only start the simulation if an agent is connected."""
        if self.player_id is not None:
            self.state = interface.GameState.RUNNING
        else:
            log.warning("Cannot start simulation: no agent connected.")

    async def on_reset_sim(self) -> None:
        """Natively called by the framework when a RESET command is received."""
        self.game.reset_game()
        self.state = interface.GameState.LOBBY

    async def process_action(self, player_id: int, action: dict[str, Any]) -> None:
        log.debug(f"Processing action from {player_id}: {action}")

        # Frontend-only custom commands
        if player_id == 0:
            cmd_raw = action.get("command") or action.get("action") or action.get("cmd")
            if isinstance(cmd_raw, str) and cmd_raw.lower() == "select_mode":
                mode = action.get("mode")
                if isinstance(mode, str):
                    await self.switch_mode(mode.lower())
                return

        # Player actions (all controllers go through the WebSocket agent path)
        if self.state == interface.GameState.RUNNING and player_id == self.player_id:
            act_type = action.get("action")
            if act_type == "move":
                direction = action.get("direction")
                if isinstance(direction, str):
                    self.game.move_player(direction)
            elif act_type == "shoot":
                self.game.shoot_laser()

    async def tick(self, dt: float) -> None:
        if self.state == interface.GameState.RUNNING and self.player_id is not None:
            self.game.update(dt)
            if self.game.game_over:
                log.info("Game Over!")
                self.state = interface.GameState.LOBBY

    def get_state(self) -> dict[str, Any]:
        state = self.game.get_state()
        state["player_id"] = self.player_id
        state["selected_mode"] = self.selected_mode
        state["active_agent_name"] = self.active_agent_name
        state["mode_notice"] = self.mode_notice
        return state

    def get_setup_payload(self) -> dict[str, Any]:
        return {
            "width": self.game.width,
            "height": self.game.height,
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: Arguments to parse; ``None`` reads ``sys.argv``.

    Returns:
        The parsed options: host, port, seed and fps.
    """
    parser = argparse.ArgumentParser(description="Space Invaders Game Server")
    parser.add_argument("--host", "-H", type=str, default=DEFAULT_HOST, help="Host address")
    parser.add_argument("--port", "-p", type=int, default=DEFAULT_PORT, help="Port to run on")
    parser.add_argument("--seed", "-s", type=int, default=None, help="Random seed (default: system random)")
    parser.add_argument("--fps", "-f", type=int, default=DEFAULT_FPS, help="Simulation frames per second")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Runs the game server and its web viewer until interrupted."""
    args = parse_args(argv)
    # Imported here so that importing this module never starts the framework app.
    from aigf.main import run_app

    if args.seed is None:
        log.info("No seed given: using system random.")
    else:
        log.info(f"Using seed {args.seed}.")

    server_instance = SpaceInvadersGameServer(
        seed=args.seed,
        fps=args.fps,
        host=args.host,
        port=args.port,
    )
    try:
        run_app(server_instance, host=args.host, port=args.port)
    finally:
        server_instance.cleanup_sync()


if __name__ == "__main__":
    main()
