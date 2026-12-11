__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import asyncio
import contextlib
import socket
import unittest
from pathlib import Path
from typing import Any

from agents.base_agent import BaseAgent
from agents.dummy_agent import DummyAgent
from agents.ppo_agent import PPOAgent
from agents.scripted_agent import ScriptedAgent
from server.server import VALID_MODES, VIEWER_DIR, SpaceInvadersGameServer, parse_args


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SlowTestAgent(BaseAgent):
    """Simulates an agent whose deliberation takes longer than the broadcast interval."""

    def __init__(self, server_uri: str, delay: float = 0.08) -> None:
        super().__init__(server_uri=server_uri, agent_name="SlowLagTest")
        self.delay = delay
        self.processed_frames = 0

    async def deliberate(self) -> dict[str, Any] | None:
        self.processed_frames += 1
        await asyncio.sleep(self.delay)
        return {"action": "shoot"}


class TestServer(unittest.TestCase):
    def test_defaults(self):
        args = parse_args([])
        self.assertEqual((args.host, args.port, args.seed, args.fps), ("0.0.0.0", 8765, None, 30))

    def test_seed_short_and_long(self):
        self.assertEqual(parse_args(["-s", "5"]).seed, 5)
        self.assertEqual(parse_args(["--seed", "9"]).seed, 9)

    def test_server_definition(self):
        srv = SpaceInvadersGameServer(seed=1, fps=20)
        self.assertTrue(srv.is_real_time)
        self.assertEqual(srv.fps, 20)
        self.assertEqual(srv.game.seed, 1)
        self.assertEqual(srv.static_dirs, [str(VIEWER_DIR)])
        self.assertTrue((VIEWER_DIR / "index.html").is_file())
        self.assertEqual(srv.get_setup_payload(), {"width": 11, "height": 11})
        self.assertEqual(VALID_MODES, ("human", "dummy", "scripted", "ppo"))

        state = srv.get_state()
        self.assertEqual(state["selected_mode"], "human")
        self.assertEqual(state["active_agent_name"], "None")
        self.assertEqual(state["mode_notice"], "")

    def test_mode_switch_validation_and_cli_handshake(self):
        async def _run():
            srv = SpaceInvadersGameServer(seed=1, fps=30)

            # Invalid 'external' mode must be rejected cleanly
            await srv.process_action(0, {"command": "select_mode", "mode": "external"})
            self.assertEqual(srv.selected_mode, "human")
            self.assertIn("Invalid mode", srv.mode_notice)

            # Browser human agent stays in LOBBY until Start is pressed
            await srv.on_player_connect(1)
            await srv.on_handshake(1, {"client": "agent", "name": "Human (Browser WS)", "source": "browser_ui"})
            self.assertEqual(srv.active_agent_name, "Human (Browser WS)")
            self.assertEqual(srv.state.name, "LOBBY")

            # Direct CLI agent auto-starts simulation
            await srv.on_player_connect(2)
            await srv.on_handshake(2, {"client": "agent", "name": "Terminal CLI"})
            self.assertEqual(srv.active_agent_name, "Terminal CLI")
            self.assertEqual(srv.state.name, "RUNNING")

            await srv.process_action(0, {"command": "select_mode", "mode": "human"})
            self.assertEqual(srv.selected_mode, "human")
            self.assertEqual(srv.state.name, "LOBBY")
            self.assertIsNone(srv.player_id)

        asyncio.run(_run())

    def test_live_websocket_agents_and_lag_draining(self):
        from aigf.main import serve_game_instance, stop_game

        async def _run():
            port = _free_port()
            uri = f"ws://127.0.0.1:{port}/ws"
            srv = SpaceInvadersGameServer(seed=7, fps=30, host="127.0.0.1", port=port)
            server_task = asyncio.create_task(serve_game_instance(srv, "127.0.0.1", port))
            await asyncio.sleep(0.15)

            try:
                # 1. Test BaseAgent stale-frame dropping under simulated inference lag
                slow_agent = _SlowTestAgent(uri, delay=0.09)
                agent_task = asyncio.create_task(slow_agent.run())
                await asyncio.sleep(0.35)
                self.assertGreater(slow_agent.processed_frames, 0)
                self.assertGreater(slow_agent.dropped_stale_frames, 0)
                agent_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await agent_task

                # 2. Test Dummy, Scripted, and PPO (legacy 44d auto-detect) over live WebSockets
                agents_to_test: list[BaseAgent] = [
                    DummyAgent(server_uri=uri, seed=1),
                    ScriptedAgent(server_uri=uri),
                ]
                model_path = Path("models/best/best_model.zip")
                if model_path.exists():
                    ppo = PPOAgent(model_path=model_path, server_uri=uri)
                    self.assertTrue(ppo.is_legacy_model)
                    self.assertEqual(ppo.agent_name, "PPO Agent (Legacy 44d)")
                    agents_to_test.append(ppo)

                for ag in agents_to_test:
                    await srv.switch_mode("human")
                    t = asyncio.create_task(ag.run())
                    await asyncio.sleep(0.25)
                    self.assertIsNotNone(srv.player_id)
                    self.assertEqual(srv.active_agent_name, ag.agent_name)
                    self.assertEqual(srv.state.name, "RUNNING")
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await t

                # 3. Test browser-style mode switching spawning Dummy subprocess via server
                await srv.switch_mode("dummy")
                for _ in range(30):
                    if srv.player_id is not None:
                        break
                    await asyncio.sleep(0.1)
                self.assertIsNotNone(srv.player_id)
                self.assertEqual(srv.active_agent_name, "Dummy Agent")

                await srv.on_start_sim()
                await asyncio.sleep(0.2)
                self.assertEqual(srv.state.name, "RUNNING")

                await srv.switch_mode("human")
                self.assertIsNone(srv._agent_proc)
            finally:
                await srv._stop_managed_agent()
                await stop_game()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(server_task, timeout=2.0)

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
