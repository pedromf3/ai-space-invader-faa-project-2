__author__ = "Mário Antunes"
__version__ = "1.0.0"
__email__ = "mario.antunes@ua.pt"
__status__ = "Development"

import asyncio
import contextlib
import json
import logging
from typing import Any, Dict, Optional

import websockets

logging.basicConfig(level=logging.INFO, format="%(asctime)s - AGENT - %(levelname)s - %(message)s")


class BaseAgent:
    """WebSocket agent base using a decoupled latest-frame loop to prevent lag buildup."""

    def __init__(
        self,
        server_uri: str = "ws://localhost:8765/ws",
        agent_name: str = "Agent",
    ) -> None:
        self.server_uri = server_uri
        self.agent_name = agent_name
        self.current_state: Optional[Dict[str, Any]] = None
        self.player_id: Optional[int] = None
        self.dropped_stale_frames: int = 0
        self._reset_epoch: int = 0
        self._new_state_event: Optional[asyncio.Event] = None

    async def on_setup(self, data: Dict[str, Any]) -> None:
        """Hook called when initial setup payload is received."""
        return None

    async def on_reset(self) -> None:
        """Hook called when the server sends a reset notification."""
        return None

    async def _receive_loop(self, websocket: Any) -> None:
        assert self._new_state_event is not None
        async for message in websocket:
            data = json.loads(message)
            msg_type = data.get("type")

            if msg_type == "setup":
                self.player_id = data.get("player_id")
                logging.info(f"Assigned player ID: {self.player_id}")
                await self.on_setup(data)
                continue

            if msg_type == "reset":
                self.current_state = None
                self._reset_epoch += 1
                self._new_state_event.clear()
                await self.on_reset()
                continue

            if msg_type in ("state", "update"):
                if self._new_state_event.is_set():
                    self.dropped_stale_frames += 1
                self.current_state = data
                self._new_state_event.set()

    async def _action_loop(self, websocket: Any) -> None:
        assert self._new_state_event is not None
        while True:
            await self._new_state_event.wait()
            self._new_state_event.clear()
            epoch = self._reset_epoch

            action = await self.deliberate()
            if action and epoch == self._reset_epoch:
                await websocket.send(json.dumps(action))

    async def run(self) -> None:
        self._new_state_event = asyncio.Event()
        try:
            async with websockets.connect(self.server_uri, compression=None) as websocket:
                await websocket.send(json.dumps({"client": "agent", "name": self.agent_name}))
                logging.info(f"Connected to {self.server_uri} as '{self.agent_name}'")

                recv_task = asyncio.create_task(self._receive_loop(websocket))
                act_task = asyncio.create_task(self._action_loop(websocket))
                try:
                    done, pending = await asyncio.wait(
                        {recv_task, act_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
                            await task
                    for task in done:
                        exc = task.exception()
                        if exc is not None and not isinstance(exc, websockets.exceptions.ConnectionClosed):
                            raise exc
                finally:
                    for task in (recv_task, act_task):
                        if not task.done():
                            task.cancel()
                        with contextlib.suppress(asyncio.CancelledError, websockets.exceptions.ConnectionClosed):
                            await task

        except asyncio.CancelledError:
            raise
        except Exception as e:
            logging.error(f"Connection error: {e}")

    async def deliberate(self) -> Optional[Dict[str, Any]]:
        raise NotImplementedError("Subclasses must implement deliberate()")
