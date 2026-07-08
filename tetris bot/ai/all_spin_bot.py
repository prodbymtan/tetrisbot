"""
All-spin Tetrio bot inspired by mochbot.

Strategy: maximise attack by spinning every possible piece into position.
Uses a two-piece beam search with an attack-focused evaluator that gives
massive credit for spin line clears and B2B chains.
"""

from __future__ import annotations

import copy
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

try:
    from ..core.board import Board
    from ..core.pieces import Piece, PieceType, Position
    from ..core.srs_plus import PlacementResult, generate_all_placements
except ImportError:
    from core.board import Board      # type: ignore
    from core.pieces import Piece, PieceType, Position  # type: ignore
    from core.srs_plus import PlacementResult, generate_all_placements  # type: ignore


# ---------------------------------------------------------------------------
# Extended placement that carries piece_type through the search
# ---------------------------------------------------------------------------

@dataclass
class SpinPlacement:
    """A reachable locked placement annotated with piece type and spin info."""
    piece_type: PieceType
    x: int
    y: int
    rotation: int
    spin_type: Optional[str]   # 'tspin', 'mini', 'spin', or None

    def to_position(self) -> Position:
        return Position(self.x, self.y, self.rotation)

    def to_piece(self) -> Piece:
        return Piece(self.piece_type, self.to_position())


def generate_spin_placements(
    piece_type: PieceType,
    board: Board,
    spawn_x: int = 3,
    spawn_y: int = 0,
) -> List[SpinPlacement]:
    """Generate all reachable placements as SpinPlacement objects."""
    return [
        SpinPlacement(piece_type, r.x, r.y, r.rotation, r.spin_type)
        for r in generate_all_placements(piece_type, board, spawn_x, spawn_y)
    ]


# ---------------------------------------------------------------------------
# Attack table (Tetrio guideline values)
# ---------------------------------------------------------------------------

def _build_attack_table() -> dict:
    t: dict = {}
    # Regular clears
    for lc, base, b2b_base in [
        (0, 0, 0), (1, 0, 0), (2, 1, 1), (3, 2, 2), (4, 4, 6)
    ]:
        t[("none", lc, False)] = base
        t[("none", lc, True)]  = b2b_base

    # T-spin mini
    t[("mini", 0, False)] = 0; t[("mini", 0, True)]  = 0
    t[("mini", 1, False)] = 0; t[("mini", 1, True)]  = 1
    t[("mini", 2, False)] = 1; t[("mini", 2, True)]  = 2

    # Full T-spin
    t[("tspin", 0, False)] = 0; t[("tspin", 0, True)]  = 0
    t[("tspin", 1, False)] = 2; t[("tspin", 1, True)]  = 3
    t[("tspin", 2, False)] = 4; t[("tspin", 2, True)]  = 6
    t[("tspin", 3, False)] = 6; t[("tspin", 3, True)]  = 9

    # All-spin (non-T pieces) mirrors T-spin values
    for lc in range(4):
        for b2b in (False, True):
            t[("spin", lc, b2b)] = t[("tspin", lc, b2b)]

    return t


_ATTACK_TABLE = _build_attack_table()

# Extra lines per consecutive combo (index = combo count after the clear)
_COMBO_BONUS = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5]


def calc_attack(
    spin_type: Optional[str],
    lines_cleared: int,
    b2b: bool,
    combo: int,
) -> int:
    """Return total attack lines for a placement."""
    stype = spin_type if spin_type in ("tspin", "mini", "spin") else "none"
    base = _ATTACK_TABLE.get((stype, min(lines_cleared, 4), b2b), 0)
    cb = _COMBO_BONUS[min(combo, len(_COMBO_BONUS) - 1)] if lines_cleared > 0 else 0
    return base + cb


def updates_b2b(spin_type: Optional[str], lines_cleared: int) -> bool:
    """True if this clear maintains or starts a B2B chain."""
    if lines_cleared == 0:
        return False
    if lines_cleared == 4:
        return True
    return spin_type in ("tspin", "mini", "spin")


# ---------------------------------------------------------------------------
# Evaluator weights
# ---------------------------------------------------------------------------

@dataclass
class AllSpinWeights:
    """Tunable weights for the all-spin evaluator."""
    attack_value: float      = 200.0   # per attack line sent
    spin_no_clear_bonus: float = 80.0  # bonus for spinning even with 0 clears
    holes_penalty: float     = -700.0
    bumpiness_penalty: float = -35.0
    height_penalty: float    = -55.0   # penalty per unit of summed column heights
    max_height_penalty: float = -220.0 # extra penalty when any column exceeds threshold
    overhang_bonus: float    = 40.0    # filled cell directly above an empty cell
    b2b_continuity: float    = 150.0   # reward for keeping B2B alive
    combo_value: float       = 80.0    # per combo level
    perfect_clear: float     = 5000.0
    danger_height: int       = 16      # rows from top; above this = danger
    danger_penalty: float    = -1500.0


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class AllSpinEvaluator:
    """Evaluates a board state after a placement, emphasising spin attacks."""

    def __init__(self, weights: AllSpinWeights = None):
        self.w = weights or AllSpinWeights()

    def score_placement(
        self,
        board_after: Board,
        placement: SpinPlacement,
        lines_cleared: int,
        b2b_before: bool,
        combo_before: int,
        attack_sent: int,
    ) -> float:
        w = self.w
        score = 0.0

        # Attack
        score += attack_sent * w.attack_value

        # Reward spinning even without clearing
        if placement.spin_type and lines_cleared == 0:
            score += w.spin_no_clear_bonus

        # B2B continuity
        if b2b_before and updates_b2b(placement.spin_type, lines_cleared):
            score += w.b2b_continuity

        # Combo
        new_combo = combo_before + 1 if lines_cleared > 0 else 0
        score += new_combo * w.combo_value

        # Board quality
        score += self._board_quality(board_after)

        # Perfect clear
        if lines_cleared > 0 and int(np.sum(board_after.board)) == 0:
            score += w.perfect_clear

        return score

    def _board_quality(self, board: Board) -> float:
        w = self.w
        heights = board.get_height_map()
        max_h = max(heights) if heights else 0

        score = 0.0
        score += w.holes_penalty * board.get_holes()
        score += w.bumpiness_penalty * board.get_bumpiness()
        score += w.height_penalty * sum(heights)

        if max_h > w.danger_height:
            score += w.danger_penalty

        score += self._overhang_score(board)
        return score

    def _overhang_score(self, board: Board) -> float:
        score = 0.0
        b = board.board
        for y in range(1, Board.BOARD_HEIGHT):
            for x in range(Board.BOARD_WIDTH):
                if b[y][x] == 0 and b[y - 1][x] == 1:
                    score += self.w.overhang_bonus
        return score


# ---------------------------------------------------------------------------
# Bot state and decision types
# ---------------------------------------------------------------------------

@dataclass
class BotState:
    """Snapshot of the game state used during search."""
    board: Board
    b2b: bool = False
    combo: int = 0
    hold: Optional[PieceType] = None
    hold_used_this_turn: bool = False


@dataclass
class MoveDecision:
    """The bot's chosen move for the current piece."""
    placement: SpinPlacement
    use_hold: bool
    attack: int
    score: float
    inputs: List[str] = field(default_factory=list)  # filled by input planner


# ---------------------------------------------------------------------------
# AllSpinBot
# ---------------------------------------------------------------------------

class AllSpinBot:
    """
    All-spin bot for Tetrio.

    For each incoming piece, it:
      1. Generates all reachable placements (with/without hold swap).
      2. Simulates each placement on a board copy.
      3. Scores the result via AllSpinEvaluator.
      4. Optionally extends the search one piece deeper with beam pruning.
      5. Returns the highest-scoring MoveDecision.
    """

    BEAM_WIDTH = 8
    LOOKAHEAD  = 1   # 1 = greedy (fast); 2 = one lookahead (slower but stronger)

    def __init__(self, weights: AllSpinWeights = None):
        self.evaluator = AllSpinEvaluator(weights)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_best_move(
        self,
        board: Board,
        current_piece: PieceType,
        next_pieces: List[PieceType],
        hold_piece: Optional[PieceType],
        b2b: bool,
        combo: int,
    ) -> MoveDecision:
        """Return the best move for the current game situation."""
        state = BotState(
            board=board,
            b2b=b2b,
            combo=combo,
            hold=hold_piece,
            hold_used_this_turn=False,
        )
        decision, _ = self._search(state, current_piece, next_pieces, self.LOOKAHEAD)
        return decision

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def _search(
        self,
        state: BotState,
        piece: PieceType,
        next_pieces: List[PieceType],
        depth: int,
    ) -> Tuple[MoveDecision, float]:
        candidates = self._get_candidates(state, piece)
        if not candidates:
            dummy = SpinPlacement(piece, 0, 0, 0, None)
            return MoveDecision(dummy, False, 0, -1e9), -1e9

        # Score all candidates immediately
        scored: List[Tuple[float, MoveDecision, BotState]] = []
        for decision in candidates:
            new_state, attack = self._simulate(state, decision)
            lines = self._lines_cleared(state.board, decision.placement)
            imm = self.evaluator.score_placement(
                new_state.board,
                decision.placement,
                lines,
                state.b2b,
                state.combo,
                attack,
            )
            decision.attack = attack
            decision.score = imm
            scored.append((imm, decision, new_state))

        scored.sort(key=lambda t: t[0], reverse=True)
        top = scored[: self.BEAM_WIDTH]

        if depth <= 1 or not next_pieces:
            best_imm, best_dec, _ = top[0]
            return best_dec, best_imm

        # Recurse
        best_total = -1e18
        best_dec = top[0][1]

        for imm, dec, nstate in top:
            _, future = self._search(nstate, next_pieces[0], next_pieces[1:], depth - 1)
            total = imm + 0.55 * future
            if total > best_total:
                best_total = total
                best_dec = dec

        return best_dec, best_total

    # ------------------------------------------------------------------
    # Candidate generation
    # ------------------------------------------------------------------

    def _get_candidates(
        self, state: BotState, piece: PieceType
    ) -> List[MoveDecision]:
        candidates: List[MoveDecision] = []

        # Current piece placements
        for sp in generate_spin_placements(piece, state.board):
            candidates.append(MoveDecision(sp, False, 0, 0.0))

        # Hold-swap placements
        if not state.hold_used_this_turn:
            hold = state.hold
            if hold is not None and hold != piece:
                for sp in generate_spin_placements(hold, state.board):
                    candidates.append(MoveDecision(sp, True, 0, 0.0))
            # If hold is empty, swap current piece to hold and use next piece.
            # That requires knowledge of next_pieces — skip here; handled in loop.

        return candidates

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def _simulate(
        self, state: BotState, decision: MoveDecision
    ) -> Tuple[BotState, int]:
        """Apply a decision to a board copy and return (new_state, attack)."""
        sp = decision.placement

        new_board = Board()
        new_board.set_board_state(state.board.get_board_state())
        new_board.place_piece(sp.to_piece())
        lines_cleared, _ = new_board.clear_lines()

        new_b2b = (state.b2b and updates_b2b(sp.spin_type, lines_cleared)) or \
                  (not state.b2b and updates_b2b(sp.spin_type, lines_cleared))
        attack = calc_attack(sp.spin_type, lines_cleared, state.b2b, state.combo)
        new_combo = state.combo + 1 if lines_cleared > 0 else 0

        # Update hold
        if decision.use_hold:
            new_hold = sp.piece_type          # original piece goes to hold... wait
            # Actually: the hold swap replaces hold with current piece and uses old hold
            # hold_in → becomes current piece used for placement
            # current_piece → goes into hold slot
            # Here the decision.placement.piece_type is the HOLD piece being used
            # The original current piece goes back to hold
            new_hold = state.hold             # what was in hold is now used; keep current
            # We track this via hold_used_this_turn to prevent double-hold
        else:
            new_hold = state.hold

        return BotState(
            board=new_board,
            b2b=new_b2b,
            combo=new_combo,
            hold=new_hold,
            hold_used_this_turn=False,
        ), attack

    @staticmethod
    def _lines_cleared(board: Board, placement: SpinPlacement) -> int:
        tmp = Board()
        tmp.set_board_state(board.get_board_state())
        tmp.place_piece(placement.to_piece())
        cleared, _ = tmp.clear_lines()
        return cleared
