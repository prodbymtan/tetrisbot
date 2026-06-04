"""
SRS+ rotation system with 180-degree kicks and all-spin detection for Tetrio.

Extends the base SRS in pieces.py with:
  - 180-degree rotation wall kicks
  - BFS-based move generation tracking spin paths
  - All-spin detection via immobility test and T-spin 3-corner rule
"""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .pieces import Piece, PieceType, Position
from .board import Board


# ---------------------------------------------------------------------------
# 180-degree kick tables (y increases downward / screen coordinates)
# Derived from Tetrio's SRS+ implementation
# ---------------------------------------------------------------------------

_I_180: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 2): [(0, 0), (-1, 0), (2, 0), (-1, 1), (2, -2)],
    (2, 0): [(0, 0), (1, 0), (-2, 0), (1, -1), (-2, 2)],
    (1, 3): [(0, 0), (0, 1), (0, -2), (1, 1), (-2, 1)],
    (3, 1): [(0, 0), (0, -1), (0, 2), (-1, -1), (2, -1)],
}

_JLSZT_180: Dict[Tuple[int, int], List[Tuple[int, int]]] = {
    (0, 2): [(0, 0), (0, 1), (1, 1), (-1, 1), (1, 0), (-1, 0)],
    (2, 0): [(0, 0), (0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0)],
    (1, 3): [(0, 0), (-1, 0), (-1, 1), (-1, -1), (0, 1), (0, -1)],
    (3, 1): [(0, 0), (1, 0), (1, 1), (1, -1), (0, 1), (0, -1)],
}


def get_180_kicks(piece_type: PieceType, from_rot: int, to_rot: int) -> List[Tuple[int, int]]:
    """Return the 180-degree rotation kick list for a given piece and state transition."""
    if piece_type == PieceType.O:
        return [(0, 0)]
    key = (from_rot, to_rot)
    if piece_type == PieceType.I:
        return _I_180.get(key, [(0, 0)])
    return _JLSZT_180.get(key, [(0, 0)])


def get_all_kicks(
    piece_type: PieceType, from_rot: int, to_rot: int
) -> List[Tuple[int, int]]:
    """Return kick list for any rotation direction (CW, CCW, or 180)."""
    diff = (to_rot - from_rot) % 4
    if diff == 2:
        return get_180_kicks(piece_type, from_rot, to_rot)
    dummy = Piece(piece_type, Position(0, 0, from_rot))
    return dummy.get_wall_kicks(from_rot, to_rot)


# ---------------------------------------------------------------------------
# Spin detection
# ---------------------------------------------------------------------------

# T-spin corner layout: which bounding-box corners are the "front" two for
# each rotation state (indices into the 4-corner list: TL, TR, BL, BR)
_T_FRONT_CORNERS = {
    0: (0, 1),   # facing up  → top-left, top-right
    1: (1, 3),   # facing right → top-right, bottom-right
    2: (2, 3),   # facing down → bottom-left, bottom-right
    3: (0, 2),   # facing left → top-left, bottom-left
}


def _count_filled_corners(x: int, y: int, board: Board) -> Tuple[int, Tuple[bool, ...]]:
    """Return (count, (TL, TR, BL, BR)) filled status for T bounding box corners."""
    corners = ((x, y), (x + 2, y), (x, y + 2), (x + 2, y + 2))
    filled = tuple(
        (cx < 0 or cx >= Board.BOARD_WIDTH or cy < 0 or cy >= Board.BOARD_HEIGHT
         or bool(board.board[cy][cx]))
        for cx, cy in corners
    )
    return sum(filled), filled


def _detect_tspin(x: int, y: int, rotation: int, board: Board) -> Optional[str]:
    """Apply the 3-corner T rule and return 'tspin', 'mini', or None."""
    count, filled = _count_filled_corners(x, y, board)
    if count < 3:
        return None
    fi, fj = _T_FRONT_CORNERS[rotation]
    front_count = filled[fi] + filled[fj]
    return "tspin" if front_count == 2 else "mini"


def detect_spin(
    piece_type: PieceType,
    x: int,
    y: int,
    rotation: int,
    board: Board,
    last_was_rotation: bool,
) -> Optional[str]:
    """
    Detect spin type for a locked piece position.

    Returns 'tspin', 'mini', 'spin', or None.
    A placement qualifies if the last action before lock was a rotation AND
    the piece satisfies the immobility test (≥3 of 4 directions blocked).
    """
    if not last_was_rotation:
        return None

    blocked = 0
    for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
        test = Piece(piece_type, Position(x + dx, y + dy, rotation))
        if not board.is_valid_position(test):
            blocked += 1

    if blocked < 3:
        return None

    if piece_type == PieceType.O:
        return None   # O-pieces cannot spin in Tetrio

    if piece_type == PieceType.T:
        return _detect_tspin(x, y, rotation, board)

    return "spin"


# ---------------------------------------------------------------------------
# Placement result
# ---------------------------------------------------------------------------

@dataclass
class PlacementResult:
    """A reachable locked placement with spin metadata."""
    x: int
    y: int
    rotation: int
    spin_type: Optional[str]   # 'tspin', 'mini', 'spin', or None

    def to_position(self) -> Position:
        return Position(self.x, self.y, self.rotation)


# ---------------------------------------------------------------------------
# Fast validity helpers (avoid Piece object creation in inner BFS loop)
# ---------------------------------------------------------------------------

# Cache: piece_type → {rotation: [(dx, dy), ...]}
_CELL_OFFSETS: Dict[PieceType, Dict[int, List[Tuple[int, int]]]] = {}

def _get_offsets(piece_type: PieceType, rotation: int) -> List[Tuple[int, int]]:
    if piece_type not in _CELL_OFFSETS:
        _CELL_OFFSETS[piece_type] = {}
    cache = _CELL_OFFSETS[piece_type]
    if rotation not in cache:
        p = Piece(piece_type, Position(0, 0, rotation))
        cache[rotation] = p.get_occupied_cells()  # [(dx, dy)]
    return cache[rotation]


def _is_valid_fast(
    board_arr,        # numpy int8 array (H×W)
    H: int, W: int,
    offsets: List[Tuple[int, int]],
    x: int, y: int,
) -> bool:
    """Check placement validity without creating any Python objects."""
    for dx, dy in offsets:
        nx, ny = x + dx, y + dy
        if nx < 0 or nx >= W or ny < 0 or ny >= H:
            return False
        if board_arr[ny, nx]:
            return False
    return True


def _hard_drop_y(
    board_arr, H: int, W: int,
    offsets: List[Tuple[int, int]],
    x: int, y: int,
) -> int:
    """Return the lowest valid y for this piece (hard-drop destination)."""
    while True:
        ny = y + 1
        if not _is_valid_fast(board_arr, H, W, offsets, x, ny):
            return y
        y = ny


# ---------------------------------------------------------------------------
# BFS move generator
# ---------------------------------------------------------------------------

def generate_all_placements(
    piece_type: PieceType,
    board: Board,
    spawn_x: int = 3,
    spawn_y: int = 0,
) -> List[PlacementResult]:
    """
    BFS from the spawn position to discover every reachable locked placement.

    Tracks two visited sets:
      all_visited  – every (x, y, rot) the piece can occupy
      spin_visited – subset reachable with a rotation as the most recent move

    Uses pre-cached cell offsets and direct numpy array indexing to avoid
    repeated Piece object creation in the inner loop.
    """
    board_arr = board.board
    H, W = board_arr.shape

    # Pre-cache offsets for all rotations
    rot_offsets = [_get_offsets(piece_type, r) for r in range(4)]

    # Kick tables (pre-fetched)
    kick_tables: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for r in range(4):
        for delta in (1, -1, 2):
            tr = (r + delta) % 4
            key = (r, tr)
            if key not in kick_tables:
                kick_tables[key] = get_all_kicks(piece_type, r, tr)

    if not _is_valid_fast(board_arr, H, W, rot_offsets[0], spawn_x, spawn_y):
        return []

    all_visited: Set[Tuple[int, int, int]] = set()
    spin_visited: Set[Tuple[int, int, int]] = set()
    queue: deque[Tuple[int, int, int, bool]] = deque()
    queue.append((spawn_x, spawn_y, 0, False))

    while queue:
        x, y, rot, last_rot = queue.popleft()
        key = (x, y, rot)

        already_spin = key in spin_visited
        if key in all_visited and (not last_rot or already_spin):
            continue

        if not _is_valid_fast(board_arr, H, W, rot_offsets[rot], x, y):
            continue

        all_visited.add(key)
        if last_rot:
            spin_visited.add(key)

        offs = rot_offsets[rot]

        # ---- Translations ----
        for dx, dy in ((-1, 0), (1, 0), (0, 1)):
            nx, ny = x + dx, y + dy
            nkey = (nx, ny, rot)
            if nkey not in all_visited and _is_valid_fast(board_arr, H, W, offs, nx, ny):
                queue.append((nx, ny, rot, False))

        # ---- Rotations ----
        for delta in (1, -1, 2):
            to_rot = (rot + delta) % 4
            kicks = kick_tables[(rot, to_rot)]
            to_offs = rot_offsets[to_rot]
            for kx, ky in kicks:
                nx, ny = x + kx, y + ky
                if _is_valid_fast(board_arr, H, W, to_offs, nx, ny):
                    nkey = (nx, ny, to_rot)
                    if nkey not in all_visited or nkey not in spin_visited:
                        queue.append((nx, ny, to_rot, True))
                    break  # Only the first valid kick applies

    # ---- Hard-drop every visited position to find locked placements ----
    locked: Dict[Tuple[int, int, int], bool] = {}

    for vx, vy, vrot in all_visited:
        ly = _hard_drop_y(board_arr, H, W, rot_offsets[vrot], vx, vy)
        lkey = (vx, ly, vrot)
        has_spin = (vx, vy, vrot) in spin_visited
        if lkey not in locked:
            locked[lkey] = has_spin
        else:
            locked[lkey] = locked[lkey] or has_spin

    results: List[PlacementResult] = []
    for (lx, ly, lrot), has_spin_path in locked.items():
        lpiece = Piece(piece_type, Position(lx, ly, lrot))
        if not board.is_valid_position(lpiece):
            continue
        spin = detect_spin(piece_type, lx, ly, lrot, board, has_spin_path)
        results.append(PlacementResult(lx, ly, lrot, spin))

    return results
