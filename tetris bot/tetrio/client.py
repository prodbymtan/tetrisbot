"""
Tetrio WebSocket client.

Connects to the TETR.IO server, maintains the game loop, and forwards
game state to the all-spin bot which replies with moves.

Two operation modes:
  1. WebSocket mode  – connects to tetr.io directly (requires a session token).
  2. Offline/demo mode – runs a local game simulation for testing without
     an active Tetrio account.

To use WebSocket mode you need:
  • A valid TETR.IO account session token (grab it from your browser's
    cookies / localStorage after logging in: key = "tetrio-session").
  • A room ID to join (or the bot can create one).

Usage:
    bot = AllSpinBot()
    client = TetrioClient(token="YOUR_TOKEN")
    await client.connect()
    await client.join_room("ROOM_ID")
    await client.run_bot(bot)
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Callable, List, Optional

from ..ai.all_spin_bot import AllSpinBot, AllSpinWeights, MoveDecision
from .game_state import TetrioGameState
from .input_controller import InputController
from .protocol import (
    ServerCmd,
    msg_hello,
    msg_heartbeat,
    msg_join_room,
    msg_game_ready,
    msg_key_event,
    REVERSE_KEY_MAP,
    parse_message,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# WebSocket client (requires websockets library)
# ---------------------------------------------------------------------------

class TetrioClient:
    """
    Async WebSocket client for TETR.IO.

    The client manages the connection, heartbeat, and delegates
    incoming game frames to the provided AllSpinBot instance.
    """

    WS_URL     = "wss://tetr.io/"
    PING_INTERVAL = 5.0   # seconds between heartbeats

    def __init__(
        self,
        token: str = "",
        bot: AllSpinBot = None,
        weights: AllSpinWeights = None,
        think_time: float = 0.05,  # seconds the bot has to think per piece
    ):
        self.token = token
        self.bot = bot or AllSpinBot(weights)
        self.think_time = think_time
        self._ws = None
        self._running = False
        self._room_id: Optional[str] = None
        self._game_state: Optional[TetrioGameState] = None
        self._input_ctrl = InputController()
        self._on_game_over: Optional[Callable] = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    async def connect(self):
        """Open the WebSocket connection and authenticate."""
        try:
            import websockets
        except ImportError:
            raise RuntimeError(
                "websockets library not installed. Run: pip install websockets"
            )

        log.info("Connecting to %s", self.WS_URL)
        self._ws = await websockets.connect(
            self.WS_URL,
            extra_headers={"User-Agent": "TetrisAllSpinBot/1.0"},
        )
        self._running = True

        # Send authentication
        await self._send(msg_hello(self.token))
        log.info("Sent hello with token")

    async def disconnect(self):
        """Gracefully close the connection."""
        self._running = False
        if self._ws:
            await self._ws.close()

    async def join_room(self, room_id: str):
        """Join a Tetrio room."""
        self._room_id = room_id
        await self._send(msg_join_room(room_id))
        log.info("Joined room %s", room_id)

    # ------------------------------------------------------------------
    # Main game loop
    # ------------------------------------------------------------------

    async def run_bot(self, bot: AllSpinBot = None):
        """
        Start the bot game loop.

        Runs until the game ends or the connection drops.
        """
        if bot:
            self.bot = bot

        heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        try:
            async for raw_msg in self._ws:
                if not self._running:
                    break
                await self._handle_message(raw_msg)
        except Exception as exc:
            log.error("Connection error: %s", exc)
        finally:
            heartbeat_task.cancel()
            await self.disconnect()

    # ------------------------------------------------------------------
    # Message dispatch
    # ------------------------------------------------------------------

    async def _handle_message(self, raw: str):
        msg = parse_message(raw)
        if not msg:
            return

        cmd = msg.get("command", "")
        data = msg.get("data", {})

        if cmd == ServerCmd.HELLO:
            log.info("Server hello received")

        elif cmd == ServerCmd.OK:
            log.info("Auth OK")

        elif cmd == ServerCmd.ERR:
            log.error("Server error: %s", data)

        elif cmd == ServerCmd.GAME_START:
            log.info("Game started")
            await self._send(msg_game_ready())

        elif cmd == ServerCmd.GAME_FRAME:
            await self._on_game_frame(data)

        elif cmd == ServerCmd.GARBAGE_ADD:
            lines = int(data.get("lines", 0))
            log.debug("Incoming garbage: %d lines", lines)
            if self._game_state:
                self._game_state.garbage_queued += lines

        elif cmd == ServerCmd.GAME_OVER:
            log.info("Game over")
            self._running = False
            if self._on_game_over:
                self._on_game_over()

        elif cmd == ServerCmd.GAME_END:
            log.info("Match ended")
            self._running = False

    async def _on_game_frame(self, data: dict):
        """Process a game frame and send the bot's response."""
        state = TetrioGameState.from_frame_data(data)
        self._game_state = state

        if not state.is_playable():
            return

        # Give the bot a moment to think
        t0 = time.perf_counter()
        decision = self.bot.find_best_move(*state.to_bot_inputs())
        elapsed = time.perf_counter() - t0

        remaining = self.think_time - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)

        await self._execute_decision(decision)

    # ------------------------------------------------------------------
    # Executing moves via WebSocket
    # ------------------------------------------------------------------

    async def _execute_decision(self, decision: MoveDecision):
        """Translate a MoveDecision into Tetrio key events and send them."""
        sp = decision.placement

        if decision.use_hold:
            await self._send(msg_key_event("hold", True))
            await asyncio.sleep(0.02)
            await self._send(msg_key_event("hold", False))
            await asyncio.sleep(0.02)

        # Rotation
        rot_diff = sp.rotation % 4
        if rot_diff == 1:
            await self._key("rotateCW")
        elif rot_diff == 3:
            await self._key("rotateCCW")
        elif rot_diff == 2:
            await self._key("rotate180")

        # Horizontal movement
        dx = sp.x - 3  # spawn x = 3
        direction = "moveLeft" if dx < 0 else "moveRight"
        for _ in range(abs(dx)):
            await self._key(direction)

        # Hard drop
        await self._key("hardDrop")

        spin_str = f" [{sp.spin_type}]" if sp.spin_type else ""
        log.debug(
            "Placed %s at x=%d rot=%d%s  atk=%d",
            sp.piece_type.name, sp.x, sp.rotation, spin_str, decision.attack,
        )

    async def _key(self, tetrio_key: str, hold_ms: float = 0.030):
        """Send a key press + release pair."""
        await self._send(msg_key_event(tetrio_key, True))
        await asyncio.sleep(hold_ms)
        await self._send(msg_key_event(tetrio_key, False))
        await asyncio.sleep(0.015)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _send(self, msg: str):
        if self._ws:
            await self._ws.send(msg)

    async def _heartbeat_loop(self):
        while self._running:
            await asyncio.sleep(self.PING_INTERVAL)
            try:
                await self._send(msg_heartbeat())
            except Exception:
                break

    def on_game_over(self, callback: Callable):
        """Register a callback for when the game ends."""
        self._on_game_over = callback


# ---------------------------------------------------------------------------
# Offline demo client (no Tetrio account needed)
# ---------------------------------------------------------------------------

class OfflineBotRunner:
    """
    Runs the all-spin bot against a local game simulation.

    Useful for testing and visualising the bot's playstyle without
    connecting to the TETR.IO server.
    """

    def __init__(self, bot: AllSpinBot = None, weights: AllSpinWeights = None):
        self.bot = bot or AllSpinBot(weights)
        self._input_ctrl = InputController()

    def run(self, num_pieces: int = 500, display: bool = True):
        """Play num_pieces pieces and print results."""
        from ..core.board import Board
        from ..core.pieces import get_piece_bag, PieceType

        board = Board()
        b2b   = False
        combo = 0
        hold  = None
        total_attack = 0
        spin_count   = 0

        bag: List[PieceType] = []

        for n in range(num_pieces):
            if len(bag) < 7:
                bag.extend(get_piece_bag())
            current = bag.pop(0)
            next_pcs = bag[:5]

            decision = self.bot.find_best_move(
                board, current, next_pcs, hold, b2b, combo
            )

            sp = decision.placement
            if decision.use_hold:
                hold = current

            board.place_piece(sp.to_piece())
            lines, _ = board.clear_lines()

            from ..ai.all_spin_bot import calc_attack, updates_b2b
            attack = calc_attack(sp.spin_type, lines, b2b, combo)
            b2b    = (b2b and updates_b2b(sp.spin_type, lines)) or \
                     updates_b2b(sp.spin_type, lines)
            combo  = combo + 1 if lines > 0 else 0

            total_attack += attack
            if sp.spin_type:
                spin_count += 1

            if display and n < 20:
                self._input_ctrl._print_move(decision)

            if board.is_game_over():
                print(f"Game over at piece {n}")
                break

        print(f"\n=== Results ({n+1} pieces) ===")
        print(f"Total attack  : {total_attack}")
        print(f"Spin placements: {spin_count}")
        print(f"Spin rate     : {spin_count/(n+1)*100:.1f}%")
        print(f"Attack/piece  : {total_attack/(n+1):.2f}")
        if display:
            print("\nFinal board:")
            print(board)
