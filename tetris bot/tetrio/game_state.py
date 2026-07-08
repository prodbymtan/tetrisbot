"""
Tetrio game state container.

Bridges between raw Tetrio protocol data and the internal Board/Piece
objects used by the all-spin bot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..core.board import Board
from ..core.pieces import Piece, PieceType, Position


_PIECE_MAP = {
    "I": PieceType.I, "O": PieceType.O, "T": PieceType.T,
    "S": PieceType.S, "Z": PieceType.Z, "J": PieceType.J, "L": PieceType.L,
}


def _to_ptype(name: Optional[str]) -> Optional[PieceType]:
    if name is None:
        return None
    return _PIECE_MAP.get(name.upper())


@dataclass
class TetrioGameState:
    """
    Snapshot of one Tetrio game frame as received from the server.

    Attributes mirror the fields sent in Tetrio's game.frame messages.
    """
    board: Board = field(default_factory=Board)
    current_piece: Optional[PieceType] = None
    hold_piece: Optional[PieceType]    = None
    next_pieces: List[PieceType]       = field(default_factory=list)
    garbage_queued: int                = 0
    b2b: bool                          = False
    combo: int                         = 0
    lines_cleared: int                 = 0
    attack_sent: int                   = 0
    game_over: bool                    = False

    # Raw board grid received from the server (before conversion)
    _raw_board: Optional[List[List]] = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def from_frame_data(cls, data: dict) -> "TetrioGameState":
        """
        Build a TetrioGameState from a Tetrio game.frame payload dict.

        Expected keys (all optional with sensible defaults):
          board, currentPiece, holdPiece, nextPieces,
          garbageQueued, b2b, combo, linesCleared, attackSent
        """
        state = cls()

        raw = data.get("board", [])
        state._raw_board = raw
        if raw:
            state.board = cls._parse_board(raw)

        state.current_piece = _to_ptype(data.get("currentPiece"))
        state.hold_piece    = _to_ptype(data.get("holdPiece"))
        state.next_pieces   = [
            pt for pt in (_to_ptype(p) for p in data.get("nextPieces", []))
            if pt is not None
        ]
        state.garbage_queued = int(data.get("garbageQueued", 0))
        state.b2b            = bool(data.get("b2b", False))
        state.combo          = int(data.get("combo", 0))
        state.lines_cleared  = int(data.get("linesCleared", 0))
        state.attack_sent    = int(data.get("attackSent", 0))
        state.game_over      = bool(data.get("gameOver", False))

        return state

    @staticmethod
    def _parse_board(raw: List[List]) -> Board:
        """Convert a 2D list (Tetrio format) to a Board object."""
        board = Board()
        rows = len(raw)
        cols = len(raw[0]) if rows else Board.BOARD_WIDTH

        # Tetrio may send fewer rows than 20 (rows from top may be omitted)
        offset = Board.BOARD_HEIGHT - rows
        offset = max(offset, 0)

        for y, row in enumerate(raw):
            dest_y = offset + y
            if dest_y >= Board.BOARD_HEIGHT:
                break
            for x, cell in enumerate(row):
                if x >= Board.BOARD_WIDTH:
                    break
                board.board[dest_y][x] = 1 if cell else 0

        return board

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def is_playable(self) -> bool:
        """True if a move can be made right now."""
        return (
            not self.game_over
            and self.current_piece is not None
        )

    def to_bot_inputs(self):
        """Return the tuple expected by AllSpinBot.find_best_move."""
        return (
            self.board,
            self.current_piece,
            self.next_pieces,
            self.hold_piece,
            self.b2b,
            self.combo,
        )

    def __repr__(self) -> str:
        return (
            f"TetrioGameState("
            f"piece={self.current_piece}, hold={self.hold_piece}, "
            f"next={self.next_pieces[:3]}, b2b={self.b2b}, combo={self.combo})"
        )
