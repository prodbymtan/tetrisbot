"""
Tetrio WebSocket protocol definitions.

TETR.IO uses a custom JSON-over-WebSocket protocol.
Message format: {"id": <int>, "command": "<str>", "data": {...}}

References: community reverse-engineering of the TETR.IO protocol.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Message IDs (client → server)
# ---------------------------------------------------------------------------

class ClientCmd(str, Enum):
    HELLO      = "hello"
    HEARTBEAT  = "heartbeat"
    DIE        = "die"
    CHAT       = "chat"
    ROOM_JOIN  = "joinroom"
    ROOM_LEAVE = "leaveroom"
    ROOM_SET   = "room.setid"
    GAME_START = "game.start"
    GAME_READY = "game.ready"
    GAME_MOVE  = "game.keydown"     # key event
    GAME_KEY_UP = "game.keyup"


# ---------------------------------------------------------------------------
# Message IDs (server → client)
# ---------------------------------------------------------------------------

class ServerCmd(str, Enum):
    HELLO        = "hello"
    ERR          = "err"
    AUTHORIZE    = "authorize"
    OK           = "ok"
    NOPE         = "nope"
    MIGRATE      = "migrate"
    ROOM_JOIN    = "room.join"
    ROOM_UPDATE  = "room.update"
    GAME_START   = "game.start"
    GAME_FRAME   = "game.frame"     # per-frame state update
    GAME_OVER    = "game.gameover"
    GAME_END     = "game.end"
    GARBAGE_ADD  = "game.garbage"   # incoming garbage


# ---------------------------------------------------------------------------
# Piece / board encoding used by Tetrio
# ---------------------------------------------------------------------------

PIECE_NAMES = {
    "I": 0, "O": 1, "T": 2, "S": 3, "Z": 4, "J": 5, "L": 6,
    0: "I", 1: "O", 2: "T", 3: "S", 4: "Z", 5: "J", 6: "L",
}

# Tetrio key names → our internal action names
TETRIO_KEY_MAP = {
    "moveLeft":       "left",
    "moveRight":      "right",
    "softDrop":       "soft_drop",
    "hardDrop":       "hard_drop",
    "rotateCW":       "rotate_cw",
    "rotateCCW":      "rotate_ccw",
    "rotate180":      "rotate_180",
    "hold":           "hold",
    "sonicDrop":      "sonic_drop",
}

REVERSE_KEY_MAP = {v: k for k, v in TETRIO_KEY_MAP.items()}


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------

_msg_id = 0

def _next_id() -> int:
    global _msg_id
    _msg_id += 1
    return _msg_id


def make_message(command: str, data: Optional[Dict] = None) -> str:
    """Serialise a client→server message as JSON."""
    msg: Dict[str, Any] = {"id": _next_id(), "command": command}
    if data:
        msg["data"] = data
    return json.dumps(msg)


def parse_message(raw: str) -> Optional[Dict]:
    """Parse a server→client message. Returns None on parse error."""
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Specific message constructors
# ---------------------------------------------------------------------------

def msg_hello(token: str) -> str:
    return make_message(ClientCmd.HELLO, {"token": token})


def msg_heartbeat() -> str:
    return make_message(ClientCmd.HEARTBEAT, {"time": int(time.time() * 1000)})


def msg_join_room(room_id: str) -> str:
    return make_message(ClientCmd.ROOM_JOIN, {"roomID": room_id})


def msg_game_ready() -> str:
    return make_message(ClientCmd.GAME_READY, {})


def msg_key_event(key_name: str, pressed: bool, subframe: float = 0.0) -> str:
    """Send a key press or release event."""
    cmd = ClientCmd.GAME_MOVE if pressed else ClientCmd.GAME_KEY_UP
    return make_message(cmd, {
        "key": key_name,
        "subframe": subframe,
        "frame": int(time.time() * 1000),
    })


# ---------------------------------------------------------------------------
# Parsing helpers for game frame data
# ---------------------------------------------------------------------------

def parse_board(raw_board: List[List[int]]) -> "np.ndarray":
    """Convert Tetrio board array to numpy int8 array."""
    import numpy as np
    rows = len(raw_board)
    cols = len(raw_board[0]) if rows else 10
    arr = np.zeros((rows, cols), dtype=np.int8)
    for y, row in enumerate(raw_board):
        for x, cell in enumerate(row):
            arr[y][x] = 1 if cell else 0
    return arr


def parse_piece_type(name: Optional[str]) -> Optional[int]:
    """Convert Tetrio piece name string to internal PieceType value."""
    if name is None:
        return None
    return PIECE_NAMES.get(name.upper())
