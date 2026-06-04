"""
simulate.py — Visual simulation of the all-spin Tetrio bot (mochbot style).

Displays a live pygame window showing the bot playing Tetris with the
all-spin strategy: every possible piece is spun into position, T-spins,
S/Z/J/L/I spins are chained together to maximise attack.

Controls:
  SPACE   – pause / resume
  R       – restart
  +/-     – speed up / slow down
  Q / ESC – quit
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import random
import pygame
import numpy as np

from core.board import Board
from core.pieces import Piece, PieceType, Position, get_piece_bag
from core.srs_plus import generate_all_placements
from ai.all_spin_bot import (
    AllSpinBot, AllSpinWeights, SpinPlacement,
    calc_attack, updates_b2b,
)

# ---------------------------------------------------------------------------
# Visual constants
# ---------------------------------------------------------------------------

CELL      = 32          # pixels per cell
COLS, ROWS = 10, 20
BOARD_W   = COLS * CELL
BOARD_H   = ROWS * CELL

PANEL_W   = 220
WIN_W     = BOARD_W + PANEL_W + 3   # board + divider + panel
WIN_H     = BOARD_H

FPS       = 60

# Piece colours (RGBA)
PIECE_COLORS = {
    PieceType.I: (0,   220, 220),
    PieceType.O: (230, 200,  0),
    PieceType.T: (170,  0, 220),
    PieceType.S: (0,   200,  50),
    PieceType.Z: (220,  30,  30),
    PieceType.J: (30,   80, 220),
    PieceType.L: (230, 120,   0),
}
GHOST_COLOR  = (80, 80, 80, 100)
BG_COLOR     = (18, 18, 28)
GRID_COLOR   = (35, 35, 55)
PANEL_BG     = (22, 22, 36)
DIVIDER      = (55, 55, 80)
TEXT_COLOR   = (210, 210, 230)
DIM_COLOR    = (100, 100, 120)
SPIN_COLORS  = {
    "tspin": (200, 80, 255),
    "mini":  (150, 80, 200),
    "spin":  (80, 200, 255),
}
GARBAGE_COLOR = (100, 100, 100)

# ---------------------------------------------------------------------------
# Helper: draw a single cell
# ---------------------------------------------------------------------------

def draw_cell(surf, col, row, color, alpha=255, ox=0, oy=0, size=CELL, border=2):
    x = ox + col * size
    y = oy + row * size
    inner = pygame.Rect(x + border, y + border, size - border*2, size - border*2)
    if alpha < 255:
        s = pygame.Surface((size - border*2, size - border*2), pygame.SRCALPHA)
        s.fill((*color[:3], alpha))
        surf.blit(s, inner.topleft)
    else:
        pygame.draw.rect(surf, color, inner)
        # Highlight top edge
        highlight = tuple(min(255, c + 60) for c in color[:3])
        pygame.draw.line(surf, highlight, inner.topleft, inner.topright, 1)


def draw_piece_preview(surf, piece_type, cx, cy, cell_size=22):
    """Draw a small piece preview centred at (cx, cy)."""
    if piece_type is None:
        return
    dummy = Piece(piece_type, Position(0, 0, 0))
    cells = dummy.get_occupied_cells()
    if not cells:
        return
    xs = [c[0] for c in cells]
    ys = [c[1] for c in cells]
    w  = (max(xs) - min(xs) + 1) * cell_size
    h  = (max(ys) - min(ys) + 1) * cell_size
    ox = cx - w // 2 - min(xs) * cell_size
    oy = cy - h // 2 - min(ys) * cell_size
    color = PIECE_COLORS[piece_type]
    for bx, by in cells:
        x = ox + bx * cell_size
        y = oy + by * cell_size
        r = pygame.Rect(x + 2, y + 2, cell_size - 4, cell_size - 4)
        pygame.draw.rect(surf, color, r)
        hi = tuple(min(255, c + 50) for c in color)
        pygame.draw.line(surf, hi, r.topleft, r.topright, 1)


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

class GameState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board       = Board()
        self.bag: list   = []
        self.b2b         = False
        self.combo       = 0
        self.hold        = None
        self.attack      = 0
        self.pieces      = 0
        self.lines       = 0
        self.spin_count  = 0
        self.spin_log: list[tuple] = []   # (spin_type, attack, timer)
        self.game_over   = False
        self._refill_bag()

    def _refill_bag(self):
        while len(self.bag) < 14:
            self.bag.extend(get_piece_bag())

    def current(self):
        self._refill_bag()
        return self.bag[0]

    def next_pieces(self, n=5):
        self._refill_bag()
        return self.bag[1:1+n]

    def apply(self, decision):
        """Apply a MoveDecision and return lines_cleared, attack_sent."""
        sp = decision.placement
        current = self.bag.pop(0)

        if decision.use_hold:
            self.hold = current

        piece = sp.to_piece()
        self.board.place_piece(piece)
        cleared, _ = self.board.clear_lines()

        atk = calc_attack(sp.spin_type, cleared, self.b2b, self.combo)
        new_b2b = updates_b2b(sp.spin_type, cleared)
        self.b2b   = (self.b2b and new_b2b) or new_b2b
        self.combo = self.combo + 1 if cleared > 0 else 0

        self.attack += atk
        self.pieces += 1
        self.lines  += cleared
        if sp.spin_type:
            self.spin_count += 1
            self.spin_log.append((sp.spin_type, atk, time.time()))

        # prune old spin messages
        now = time.time()
        self.spin_log = [(st, a, t) for st, a, t in self.spin_log if now - t < 2.5]

        if self.board.is_game_over():
            self.game_over = True

        return cleared, atk


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class Renderer:
    def __init__(self, surf: pygame.Surface):
        self.surf = surf
        pygame.font.init()
        self.font_big  = pygame.font.SysFont("monospace", 22, bold=True)
        self.font_med  = pygame.font.SysFont("monospace", 17)
        self.font_sm   = pygame.font.SysFont("monospace", 13)
        self.font_spin = pygame.font.SysFont("monospace", 28, bold=True)

    def draw_background(self):
        self.surf.fill(BG_COLOR)
        # Grid
        for c in range(COLS + 1):
            x = c * CELL
            pygame.draw.line(self.surf, GRID_COLOR, (x, 0), (x, BOARD_H))
        for r in range(ROWS + 1):
            y = r * CELL
            pygame.draw.line(self.surf, GRID_COLOR, (0, y), (BOARD_W, y))
        # Divider
        pygame.draw.line(self.surf, DIVIDER, (BOARD_W + 1, 0), (BOARD_W + 1, WIN_H), 2)
        # Panel background
        pygame.draw.rect(self.surf, PANEL_BG, (BOARD_W + 3, 0, PANEL_W, WIN_H))

    def draw_board(self, board: Board):
        for y in range(ROWS):
            for x in range(COLS):
                if board.board[y][x]:
                    draw_cell(self.surf, x, y, (160, 160, 175))

    def draw_ghost(self, board: Board, placement: SpinPlacement):
        """Draw ghost piece (drop shadow)."""
        drop = board.get_drop_position(
            Piece(placement.piece_type, Position(placement.x, 0, placement.rotation))
        )
        if drop is None:
            return
        ghost = Piece(placement.piece_type, drop)
        color  = PIECE_COLORS[placement.piece_type]
        for bx, by in ghost.get_occupied_cells():
            if 0 <= bx < COLS and 0 <= by < ROWS:
                draw_cell(self.surf, bx, by, color, alpha=50)

    def draw_placement(self, placement: SpinPlacement):
        """Draw the landing piece (bright colour)."""
        piece  = placement.to_piece()
        color  = PIECE_COLORS[placement.piece_type]
        for bx, by in piece.get_occupied_cells():
            if 0 <= bx < COLS and 0 <= by < ROWS:
                draw_cell(self.surf, bx, by, color)

    def draw_panel(self, gs: GameState, speed_label: str):
        px = BOARD_W + 14
        surf = self.surf

        y = 14
        def label(text, color=TEXT_COLOR, font=None):
            nonlocal y
            f = font or self.font_med
            s = f.render(text, True, color)
            surf.blit(s, (px, y))
            y += s.get_height() + 4

        label("MOCHBOT", TEXT_COLOR, self.font_big)
        label("ALL-SPIN", SPIN_COLORS["spin"], self.font_big)
        y += 10

        # Hold
        label("HOLD", DIM_COLOR, self.font_sm)
        draw_piece_preview(surf, gs.hold, px + 55, y + 22)
        y += 54

        # Next
        label("NEXT", DIM_COLOR, self.font_sm)
        for pt in gs.next_pieces(5):
            draw_piece_preview(surf, pt, px + 55, y + 18)
            y += 42
        y += 6

        # Stats
        pygame.draw.line(surf, DIVIDER, (px - 4, y), (px + PANEL_W - 18, y))
        y += 8

        def stat(key, val, hi=False):
            ksurf = self.font_sm.render(key, True, DIM_COLOR)
            vsurf = self.font_med.render(str(val), True,
                                         (80, 220, 255) if hi else TEXT_COLOR)
            surf.blit(ksurf, (px, y))
            surf.blit(vsurf, (px + PANEL_W - 18 - vsurf.get_width(), y))

        stat("ATTACK", gs.attack, hi=True); y += 22
        stat("PIECES", gs.pieces); y += 22
        stat("LINES",  gs.lines);  y += 22
        sprate = f"{gs.spin_count}/{gs.pieces}" if gs.pieces else "0/0"
        stat("SPINS",  sprate, hi=True); y += 22
        combo_s = f"x{gs.combo}" if gs.combo > 1 else "-"
        stat("COMBO",  combo_s); y += 22
        b2b_s   = "YES" if gs.b2b else "-"
        stat("B2B",    b2b_s, hi=gs.b2b); y += 22
        apg = f"{gs.attack/max(gs.pieces,1):.2f}"
        stat("ATK/PC",  apg, hi=True); y += 22
        y += 6

        pygame.draw.line(surf, DIVIDER, (px - 4, y), (px + PANEL_W - 18, y))
        y += 8
        label(f"Speed: {speed_label}", DIM_COLOR, self.font_sm)

        # Spin pop-up messages
        now = time.time()
        msg_y = BOARD_H - 140
        for spin_type, atk, t in reversed(gs.spin_log[-4:]):
            age = now - t
            if age > 2.5:
                continue
            alpha = int(255 * max(0, 1 - age / 2.5))
            scolor = SPIN_COLORS.get(spin_type, TEXT_COLOR)
            name = {"tspin": "T-SPIN", "mini": "T-MINI", "spin": "SPIN"}.get(spin_type, spin_type.upper())
            txt = f"{name}  +{atk}"
            s = self.font_spin.render(txt, True, scolor)
            s.set_alpha(alpha)
            surf.blit(s, (BOARD_W // 2 - s.get_width() // 2, msg_y))
            msg_y -= 34

    def draw_game_over(self):
        overlay = pygame.Surface((BOARD_W, BOARD_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 160))
        self.surf.blit(overlay, (0, 0))
        t1 = self.font_big.render("GAME OVER", True, (240, 60, 60))
        t2 = self.font_med.render("Press R to restart", True, TEXT_COLOR)
        self.surf.blit(t1, (BOARD_W // 2 - t1.get_width() // 2, BOARD_H // 2 - 30))
        self.surf.blit(t2, (BOARD_W // 2 - t2.get_width() // 2, BOARD_H // 2 + 12))

    def draw_paused(self):
        t = self.font_big.render("PAUSED", True, (255, 200, 40))
        self.surf.blit(t, (BOARD_W // 2 - t.get_width() // 2, BOARD_H // 2 - 16))


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

SPEEDS = [
    ("0.1×", 3.0),
    ("0.25×", 1.2),
    ("0.5×", 0.6),
    ("1×",   0.30),
    ("2×",   0.15),
    ("4×",   0.07),
    ("8×",   0.03),
    ("MAX",  0.0),
]
DEFAULT_SPEED_IDX = 3   # 1×


def run():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("MochBot All-Spin Simulation")
    clock = pygame.time.Clock()

    bot      = AllSpinBot(AllSpinWeights())
    gs       = GameState()
    renderer = Renderer(screen)

    paused       = False
    speed_idx    = DEFAULT_SPEED_IDX
    last_move_t  = time.time()
    current_dec  = None   # pending decision to animate

    def new_decision():
        nonlocal current_dec
        if gs.game_over:
            return
        current_dec = bot.find_best_move(
            gs.board,
            gs.current(),
            gs.next_pieces(),
            gs.hold,
            gs.b2b,
            gs.combo,
        )

    new_decision()

    running = True
    while running:
        dt = clock.tick(FPS) / 1000.0

        # --- Events ---
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    gs.reset()
                    new_decision()
                    last_move_t = time.time()
                elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_UP):
                    speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)
                elif ev.key in (pygame.K_MINUS, pygame.K_DOWN):
                    speed_idx = max(speed_idx - 1, 0)

        speed_label, delay = SPEEDS[speed_idx]

        # --- Bot step ---
        if not paused and not gs.game_over and current_dec is not None:
            if time.time() - last_move_t >= delay:
                gs.apply(current_dec)
                last_move_t = time.time()
                new_decision()

        # --- Draw ---
        renderer.draw_background()
        renderer.draw_board(gs.board)

        if current_dec is not None and not gs.game_over:
            renderer.draw_ghost(gs.board, current_dec.placement)
            renderer.draw_placement(current_dec.placement)

        renderer.draw_panel(gs, speed_label)

        if gs.game_over:
            renderer.draw_game_over()
        elif paused:
            renderer.draw_paused()

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run()
