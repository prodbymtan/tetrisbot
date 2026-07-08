"""
simulate.py — All-spin Tetrio bot simulation (mochbot style) — full feature set.

Modes    :  1 = Endless     2 = Sprint 40L     3 = Blitz 2:00 (garbage)
Themes   :  T = cycle themes  (Dark → Neon → Classic)
Controls :  SPACE = pause    R = restart
            ↑ / + = faster   ↓ / - = slower
            Q / ESC = quit
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import math, random, time
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple, Dict

import pygame
import numpy as np

from core.board import Board
from core.pieces import Piece, PieceType, Position, get_piece_bag
from ai.all_spin_bot import (
    AllSpinBot, AllSpinWeights, SpinPlacement,
    calc_attack, updates_b2b,
)

# ─────────────────────────────────────────────────────────────────────────────
# Layout
# ─────────────────────────────────────────────────────────────────────────────

CELL   = 30            # px per board cell
COLS   = 10
ROWS   = 20
B_W    = COLS * CELL   # 300
B_H    = ROWS * CELL   # 600

LEFT_W = 28            # garbage-queue strip
SEP    = 2             # divider
RIGHT_W = 296          # side panel
WIN_W  = LEFT_W + B_W + SEP + RIGHT_W   # 626
WIN_H  = B_H                             # 600
BX     = LEFT_W                          # board x-offset in window

FPS    = 60

# ─────────────────────────────────────────────────────────────────────────────
# Themes
# ─────────────────────────────────────────────────────────────────────────────

class Theme(Enum):
    DARK = 0; NEON = 1; CLASSIC = 2

_PIECES_DARK    = {PieceType.I:(0,210,220), PieceType.O:(230,195,0),
                   PieceType.T:(180,0,230),  PieceType.S:(0,200,50),
                   PieceType.Z:(220,30,30),  PieceType.J:(30,70,210),
                   PieceType.L:(230,110,0)}
_PIECES_NEON    = {PieceType.I:(0,255,255), PieceType.O:(255,255,0),
                   PieceType.T:(255,0,255),  PieceType.S:(0,255,0),
                   PieceType.Z:(255,0,50),   PieceType.J:(0,100,255),
                   PieceType.L:(255,150,0)}
_PIECES_CLASSIC = {PieceType.I:(100,200,230), PieceType.O:(230,200,80),
                   PieceType.T:(180,80,200),  PieceType.S:(80,200,80),
                   PieceType.Z:(200,80,80),   PieceType.J:(80,80,200),
                   PieceType.L:(200,130,60)}

THEMES: Dict[Theme, dict] = {
    Theme.DARK:    dict(bg=(14,14,24),   grid=(28,28,46),   panel=(20,20,36),
                        div=(50,50,80),  text=(210,210,230), dim=(90,90,115),
                        placed=(145,145,165), garbage=(80,80,80),
                        pieces=_PIECES_DARK),
    Theme.NEON:    dict(bg=(0,0,0),      grid=(18,18,18),   panel=(5,5,10),
                        div=(0,200,100), text=(0,255,200),  dim=(0,120,80),
                        placed=(0,130,100), garbage=(70,70,70),
                        pieces=_PIECES_NEON),
    Theme.CLASSIC: dict(bg=(0,0,0),      grid=(28,28,28),   panel=(12,12,12),
                        div=(75,75,75),  text=(240,240,240), dim=(140,140,140),
                        placed=(190,190,190), garbage=(95,95,95),
                        pieces=_PIECES_CLASSIC),
}

SPIN_COLS = {"tspin":(200,80,255), "mini":(160,80,220), "spin":(80,200,255)}

# ─────────────────────────────────────────────────────────────────────────────
# Game modes
# ─────────────────────────────────────────────────────────────────────────────

class Mode(Enum):
    ENDLESS = 0
    SPRINT  = 1   # clear 40 lines as fast as possible
    BLITZ   = 2   # 2-min survival with incoming garbage

SPRINT_TARGET   = 40
BLITZ_DURATION  = 120.0    # seconds
GARBAGE_INTERVAL = 6.0     # seconds between garbage waves

# ─────────────────────────────────────────────────────────────────────────────
# Animations
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Anim:
    kind:     str
    t0:       float
    dur:      float
    data:     dict = field(default_factory=dict)

    def progress(self) -> float:
        return min(1.0, (time.time() - self.t0) / max(self.dur, 1e-6))

    def alpha(self) -> float:
        return max(0.0, 1.0 - self.progress())

    def done(self) -> bool:
        return time.time() >= self.t0 + self.dur


# ─────────────────────────────────────────────────────────────────────────────
# Game state
# ─────────────────────────────────────────────────────────────────────────────

class GameState:
    def __init__(self, mode: Mode = Mode.ENDLESS):
        self.mode = mode
        self.reset()

    def reset(self):
        self.board      = Board()
        self.bag: list  = []
        self.b2b        = False
        self.b2b_chain  = 0
        self.combo      = 0
        self.hold: Optional[PieceType] = None

        self.attack = 0
        self.pieces = 0
        self.lines  = 0
        self.spin_count = 0
        self.perfect_clears = 0

        self.started    = False
        self.start_time = 0.0
        self.end_time   = 0.0
        self.finished   = False
        self.game_over  = False

        # Blitz / VS
        self.garbage_queue  = 0
        self._last_garbage  = 0.0

        # per-piece stats: PieceType → {placed, spins}
        self.piece_stats: Dict[PieceType, Dict[str, int]] = {
            pt: {"placed": 0, "spins": 0} for pt in PieceType
        }

        # attack log: [(label, atk_value, timestamp)]
        self.attack_log: List[Tuple[str, int, float]] = []

        # active animation events
        self.anims: List[Anim] = []

        self._refill_bag()

    # ── bag ──────────────────────────────────────────────────────────────────

    def _refill_bag(self):
        while len(self.bag) < 14:
            self.bag.extend(get_piece_bag())

    def current(self) -> PieceType:
        self._refill_bag()
        return self.bag[0]

    def next_pieces(self, n: int = 5) -> List[PieceType]:
        self._refill_bag()
        return self.bag[1:1 + n]

    # ── timers ────────────────────────────────────────────────────────────────

    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        if self.finished or self.game_over:
            return self.end_time - self.start_time
        return time.time() - self.start_time

    def blitz_remaining(self) -> float:
        return max(0.0, BLITZ_DURATION - self.elapsed())

    # ── apply decision ────────────────────────────────────────────────────────

    def apply(self, decision) -> Tuple[int, int]:
        sp      = decision.placement
        current = self.bag.pop(0)

        if not self.started:
            self.started        = True
            self.start_time     = time.time()
            self._last_garbage  = time.time()

        if decision.use_hold:
            self.hold = current

        self.board.place_piece(sp.to_piece())
        cleared, _ = self.board.clear_lines()

        atk     = calc_attack(sp.spin_type, cleared, self.b2b, self.combo)
        new_b2b = updates_b2b(sp.spin_type, cleared)
        self.b2b = (self.b2b and new_b2b) or new_b2b

        if new_b2b and cleared > 0:
            self.b2b_chain += 1
        elif cleared > 0 and not new_b2b:
            self.b2b_chain = 0

        self.combo   = self.combo + 1 if cleared > 0 else 0
        self.attack += atk
        self.pieces += 1
        self.lines  += cleared

        self.piece_stats[sp.piece_type]["placed"] += 1
        if sp.spin_type:
            self.spin_count += 1
            self.piece_stats[sp.piece_type]["spins"] += 1

        is_pc = cleared > 0 and int(np.sum(self.board.board)) == 0
        if is_pc:
            self.perfect_clears += 1

        self._fire_anims(sp, cleared, atk, is_pc)
        self._log_attack(sp, cleared, atk)

        now = time.time()
        self.attack_log = [(l, a, t) for l, a, t in self.attack_log if now - t < 14]
        self.anims      = [a for a in self.anims if not a.done()]

        # Finish conditions
        if self.board.is_game_over():
            self.game_over = True
            self.end_time  = time.time()
        elif self.mode == Mode.SPRINT and self.lines >= SPRINT_TARGET:
            self.finished = True
            self.end_time = time.time()
            self.anims.append(Anim("finish", time.time(), 99))
        elif self.mode == Mode.BLITZ and self.blitz_remaining() <= 0:
            self.finished = True
            self.end_time = time.time()
            self.anims.append(Anim("finish", time.time(), 99))

        return cleared, atk

    # ── garbage tick (called every frame) ────────────────────────────────────

    def tick_garbage(self):
        if self.mode != Mode.BLITZ or not self.started:
            return
        if self.finished or self.game_over:
            return
        if self.blitz_remaining() <= 0:
            return
        now = time.time()
        if now - self._last_garbage >= GARBAGE_INTERVAL:
            self._last_garbage = now
            wave = random.randint(1, 3)
            self.garbage_queue += wave
            self._flush_garbage()

    def _flush_garbage(self):
        n = self.garbage_queue
        if n <= 0:
            return
        self.garbage_queue = 0
        hole = random.randint(0, COLS - 1)
        for _ in range(n):
            row = np.ones(COLS, dtype=np.int8)
            row[hole] = 0
            self.board.board = np.vstack(
                [self.board.board[1:], row[np.newaxis, :]]
            )
        self.anims.append(Anim("garbage_flash", time.time(), 0.30, {"lines": n}))

    # ── internal helpers ──────────────────────────────────────────────────────

    def _fire_anims(self, sp, cleared, atk, is_pc):
        now = time.time()

        if cleared > 0:
            col = SPIN_COLS.get(sp.spin_type, (255, 255, 255))
            self.anims.append(Anim("board_flash", now, 0.22, {"color": col}))

        if is_pc:
            self.anims.append(Anim("perfect_clear", now, 2.4))

        if sp.spin_type:
            _names = {"tspin": "T-SPIN", "mini": "T-MINI", "spin": "SPIN"}
            _ls    = {0: "", 1: "SINGLE", 2: "DOUBLE", 3: "TRIPLE", 4: "QUAD"}
            label  = f"{_names[sp.spin_type]} {_ls.get(cleared, '')}".strip()
            self.anims.append(Anim("spin_pop", now, 2.5,
                {"label": label, "atk": atk, "color": SPIN_COLS[sp.spin_type]}))

        if self.combo >= 2:
            self.anims.append(Anim("combo_pop", now, 1.3, {"n": self.combo}))

        if self.b2b_chain > 0 and self.b2b_chain % 3 == 0:
            self.anims.append(Anim("b2b_pop", now, 1.6, {"chain": self.b2b_chain}))

    def _log_attack(self, sp, cleared, atk):
        _ns = {"tspin": "TSpin", "mini": "TMini", "spin": "Spin"}
        _ls = {1: "1L", 2: "2L", 3: "3L", 4: "4L"}
        if sp.spin_type:
            label = f"{_ns[sp.spin_type]} {_ls.get(cleared,'')}"
        elif cleared == 4:
            label = "TETRIS"
        elif cleared > 0:
            label = f"Clear {_ls.get(cleared,'')}"
        else:
            return
        b2b = " B2B" if self.b2b and cleared > 0 else ""
        self.attack_log.append((f"{label}{b2b}".strip(), atk, time.time()))


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def draw_cell(surf, col, row, color, alpha=255, ox=0, oy=0, sz=CELL, border=2):
    x = ox + col * sz
    y = oy + row * sz
    r = pygame.Rect(x + border, y + border, sz - border * 2, sz - border * 2)
    if alpha < 255:
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        s.fill((*color[:3], alpha))
        surf.blit(s, r.topleft)
    else:
        pygame.draw.rect(surf, color, r)
        hi = tuple(min(255, c + 55) for c in color[:3])
        pygame.draw.line(surf, hi, r.topleft, (r.right - 1, r.top), 1)


def draw_piece_preview(surf, piece_type, cx, cy, sz=20, colors=None):
    if piece_type is None:
        return
    if colors is None:
        colors = _PIECES_DARK
    dummy = Piece(piece_type, Position(0, 0, 0))
    cells = dummy.get_occupied_cells()
    xs = [c[0] for c in cells]; ys = [c[1] for c in cells]
    pw = (max(xs) - min(xs) + 1) * sz
    ph = (max(ys) - min(ys) + 1) * sz
    ox = cx - pw // 2 - min(xs) * sz
    oy = cy - ph // 2 - min(ys) * sz
    col = colors[piece_type]
    for bx, by in cells:
        r = pygame.Rect(ox + bx * sz + 2, oy + by * sz + 2, sz - 4, sz - 4)
        pygame.draw.rect(surf, col, r)
        hi = tuple(min(255, c + 50) for c in col)
        pygame.draw.line(surf, hi, r.topleft, (r.right - 1, r.top), 1)


def fmt_time(secs: float) -> str:
    m  = int(secs) // 60
    s  = int(secs) % 60
    ms = int((secs - int(secs)) * 1000)
    return f"{m}:{s:02d}.{ms:03d}"


# ─────────────────────────────────────────────────────────────────────────────
# Renderer
# ─────────────────────────────────────────────────────────────────────────────

class Renderer:
    def __init__(self, surf: pygame.Surface, theme: Theme = Theme.DARK):
        self.surf  = surf
        self.theme = theme
        pygame.font.init()
        self.f_title = pygame.font.SysFont("monospace", 21, bold=True)
        self.f_big   = pygame.font.SysFont("monospace", 18, bold=True)
        self.f_med   = pygame.font.SysFont("monospace", 15)
        self.f_sm    = pygame.font.SysFont("monospace", 12)
        self.f_pop   = pygame.font.SysFont("monospace", 30, bold=True)
        self.f_combo = pygame.font.SysFont("monospace", 42, bold=True)

    @property
    def th(self):
        return THEMES[self.theme]

    # ── background ────────────────────────────────────────────────────────────

    def draw_background(self):
        self.surf.fill(self.th["bg"])
        # Left strip
        pygame.draw.rect(self.surf, self.th["panel"], (0, 0, LEFT_W, WIN_H))
        # Grid
        for c in range(COLS + 1):
            pygame.draw.line(self.surf, self.th["grid"],
                             (BX + c * CELL, 0), (BX + c * CELL, B_H))
        for r in range(ROWS + 1):
            pygame.draw.line(self.surf, self.th["grid"],
                             (BX, r * CELL), (BX + B_W, r * CELL))
        # Divider
        pygame.draw.rect(self.surf, self.th["div"],
                         (BX + B_W, 0, SEP, WIN_H))
        # Panel bg
        pygame.draw.rect(self.surf, self.th["panel"],
                         (BX + B_W + SEP, 0, RIGHT_W, WIN_H))

    # ── garbage strip ─────────────────────────────────────────────────────────

    def draw_garbage_strip(self, gs: GameState):
        if gs.garbage_queue <= 0 and gs.mode != Mode.BLITZ:
            return
        q = gs.garbage_queue
        bar_h = min(B_H, q * CELL)
        r = pygame.Rect(4, B_H - bar_h, LEFT_W - 8, bar_h)
        pygame.draw.rect(self.surf, (200, 40, 40), r)
        # Label
        if q > 0:
            s = self.f_sm.render(str(q), True, (255, 100, 100))
            self.surf.blit(s, (LEFT_W // 2 - s.get_width() // 2, B_H - bar_h - 16))

    # ── board ─────────────────────────────────────────────────────────────────

    def draw_board(self, board: Board):
        placed_col = self.th["placed"]
        garbage_col = self.th["garbage"]
        b = board.board
        for y in range(ROWS):
            for x in range(COLS):
                if b[y][x]:
                    # Distinguish garbage (fully filled rows at bottom) roughly
                    draw_cell(self.surf, x, y, placed_col, ox=BX)

    def draw_ghost(self, board: Board, pl: SpinPlacement):
        p = Piece(pl.piece_type, Position(pl.x, 0, pl.rotation))
        drop = board.get_drop_position(p)
        if not drop:
            return
        col = self.th["pieces"][pl.piece_type]
        for bx, by in Piece(pl.piece_type, drop).get_occupied_cells():
            if 0 <= bx < COLS and 0 <= by < ROWS:
                draw_cell(self.surf, bx, by, col, alpha=45, ox=BX)

    def draw_active_piece(self, pl: SpinPlacement):
        col = self.th["pieces"][pl.piece_type]
        for bx, by in pl.to_piece().get_occupied_cells():
            if 0 <= bx < COLS and 0 <= by < ROWS:
                draw_cell(self.surf, bx, by, col, ox=BX)

    # ── board animations ──────────────────────────────────────────────────────

    def draw_board_anims(self, gs: GameState):
        now = time.time()
        for anim in gs.anims:
            if anim.kind == "board_flash":
                a = int(anim.alpha() * 120)
                if a > 0:
                    s = pygame.Surface((B_W, B_H), pygame.SRCALPHA)
                    s.fill((*anim.data["color"], a))
                    self.surf.blit(s, (BX, 0))

            elif anim.kind == "garbage_flash":
                a = int(anim.alpha() * 140)
                if a > 0:
                    n = anim.data["lines"]
                    s = pygame.Surface((B_W, n * CELL), pygame.SRCALPHA)
                    s.fill((200, 40, 40, a))
                    self.surf.blit(s, (BX, B_H - n * CELL))

            elif anim.kind == "perfect_clear":
                # Rainbow cycling overlay
                hue = (now * 120) % 360
                r2, g2, b2 = self._hsv(hue, 1, 1)
                a = int(anim.alpha() * 180)
                if a > 0:
                    s = pygame.Surface((B_W, B_H), pygame.SRCALPHA)
                    s.fill((r2, g2, b2, a))
                    self.surf.blit(s, (BX, 0))
                # "PERFECT CLEAR" text
                p_alpha = int(min(1.0, anim.alpha() * 2.5) * 255)
                self._center_text("PERFECT CLEAR", self.f_pop,
                                  (255, 255, 100), B_H // 2 - 20,
                                  ox=BX, w=B_W, alpha=p_alpha)

    def _hsv(self, h, s, v) -> Tuple[int, int, int]:
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(h / 360, s, v)
        return int(r * 255), int(g * 255), int(b * 255)

    # ── overlay popups ────────────────────────────────────────────────────────

    def draw_popups(self, gs: GameState):
        spin_y   = B_H - 170
        combo_y  = B_H // 2 - 80
        b2b_y    = 60

        for anim in gs.anims:
            a = int(anim.alpha() * 255)
            if a <= 0:
                continue

            if anim.kind == "spin_pop":
                col = anim.data["color"]
                atk = anim.data["atk"]
                lbl = anim.data["label"]
                self._center_text(lbl, self.f_pop, col, spin_y,
                                  ox=BX, w=B_W, alpha=a)
                if atk:
                    self._center_text(f"+{atk} ATK", self.f_big,
                                      (255, 220, 80), spin_y + 36,
                                      ox=BX, w=B_W, alpha=a)
                spin_y += 76

            elif anim.kind == "combo_pop":
                n = anim.data["n"]
                self._center_text(f"COMBO", self.f_pop,
                                  (255, 200, 0), combo_y,
                                  ox=BX, w=B_W, alpha=a)
                self._center_text(f"×{n}", self.f_combo,
                                  (255, 230, 60), combo_y + 34,
                                  ox=BX, w=B_W, alpha=a)

            elif anim.kind == "b2b_pop":
                ch = anim.data["chain"]
                self._center_text(f"B2B CHAIN ×{ch}", self.f_big,
                                  (160, 80, 255), b2b_y,
                                  ox=BX, w=B_W, alpha=a)

    def _center_text(self, txt, font, color, y, ox=0, w=B_W, alpha=255):
        s = font.render(txt, True, color)
        if alpha < 255:
            s.set_alpha(alpha)
        self.surf.blit(s, (ox + w // 2 - s.get_width() // 2, y))

    # ── right panel ───────────────────────────────────────────────────────────

    def draw_panel(self, gs: GameState, mode: Mode, speed_label: str,
                   theme: Theme, all_themes: list):
        th   = self.th
        px   = BX + B_W + SEP + 10
        pw   = RIGHT_W - 14
        surf = self.surf
        y    = 10

        def hline():
            nonlocal y
            pygame.draw.line(surf, th["div"], (px - 4, y), (px + pw, y))
            y += 6

        def label(txt, col=None, font=None, right=None):
            nonlocal y
            f   = font or self.f_med
            c   = col or th["text"]
            s   = f.render(txt, True, c)
            if right:
                rs = f.render(str(right), True, th["text"])
                surf.blit(s, (px, y))
                surf.blit(rs, (px + pw - rs.get_width(), y))
            else:
                surf.blit(s, (px, y))
            y += s.get_height() + 3

        # ── title ──
        label("MOCHBOT", (80, 200, 255), self.f_title)
        label("ALL-SPIN", SPIN_COLS["spin"], self.f_title)
        y += 4
        hline()

        # ── mode buttons ──
        btn_w = (pw - 4) // 3
        btn_h = 22
        modes = [Mode.ENDLESS, Mode.SPRINT, Mode.BLITZ]
        names = ["ENDLESS", "SPRINT", "BLITZ"]
        for i, (m, n) in enumerate(zip(modes, names)):
            bx2 = px - 4 + i * (btn_w + 2)
            active = m == mode
            col_bg = (50, 80, 150) if active else (35, 35, 55)
            col_tx = (200, 230, 255) if active else th["dim"]
            pygame.draw.rect(surf, col_bg, (bx2, y, btn_w, btn_h), border_radius=3)
            s = self.f_sm.render(n, True, col_tx)
            surf.blit(s, (bx2 + btn_w // 2 - s.get_width() // 2,
                          y + btn_h // 2 - s.get_height() // 2))
        y += btn_h + 6
        hline()

        # ── hold ──
        label("HOLD", th["dim"], self.f_sm)
        draw_piece_preview(surf, gs.hold, px + pw // 4, y + 24,
                           sz=18, colors=th["pieces"])
        y += 52

        # ── next ──
        label("NEXT", th["dim"], self.f_sm)
        for pt in gs.next_pieces(5):
            draw_piece_preview(surf, pt, px + pw // 4, y + 18,
                               sz=17, colors=th["pieces"])
            y += 38
        y += 4
        hline()

        # ── timer / sprint lines ──
        if mode == Mode.SPRINT:
            done = gs.finished or gs.game_over
            t = gs.elapsed()
            rem_lines = max(0, SPRINT_TARGET - gs.lines)
            tcol = (80, 255, 150) if done else th["text"]
            label("SPRINT 40L", th["dim"], self.f_sm)
            label(fmt_time(t), tcol, self.f_big)
            label(f"{rem_lines} lines left", th["dim"], self.f_sm)
            y += 2
            hline()

        elif mode == Mode.BLITZ:
            rem = gs.blitz_remaining()
            tcol = (255, 80, 80) if rem < 15 else th["text"]
            label("TIME LEFT", th["dim"], self.f_sm)
            label(fmt_time(rem), tcol, self.f_big)
            y += 2
            hline()

        # ── stats ──
        def stat(k, v, hi=False):
            nonlocal y
            ks = self.f_sm.render(k, True, th["dim"])
            vs = self.f_med.render(str(v), True,
                                   (80, 220, 255) if hi else th["text"])
            surf.blit(ks, (px, y))
            surf.blit(vs, (px + pw - vs.get_width(), y))
            y += 20

        stat("ATTACK",   gs.attack, hi=True)
        stat("PIECES",   gs.pieces)
        stat("LINES",    gs.lines)
        stat("SPINS",    f"{gs.spin_count}/{gs.pieces}", hi=True)
        stat("COMBO",    f"×{gs.combo}" if gs.combo > 1 else "—")
        stat("B2B",      f"×{gs.b2b_chain}" if gs.b2b else "—", hi=gs.b2b)
        stat("ATK/PC",   f"{gs.attack / max(gs.pieces, 1):.2f}", hi=True)
        if gs.perfect_clears:
            stat("PC!",  gs.perfect_clears, hi=True)
        y += 2
        hline()

        # ── attack log ──
        label("RECENT ATTACKS", th["dim"], self.f_sm)
        log = gs.attack_log[-8:]
        now = time.time()
        for lbl, atk, ts in reversed(log):
            age   = now - ts
            fade  = max(0.3, 1.0 - age / 14)
            r2, g2, b2 = th["text"]
            col_l = (int(r2 * fade), int(g2 * fade), int(b2 * fade))
            col_a = (int(80 * fade), int(220 * fade), int(100 * fade))
            ls = self.f_sm.render(lbl, True, col_l)
            as_ = self.f_sm.render(f"+{atk}", True, col_a)
            surf.blit(ls, (px, y))
            surf.blit(as_, (px + pw - as_.get_width(), y))
            y += 16
            if y > WIN_H - 40:
                break
        hline()

        # ── footer ──
        label(f"Speed: {speed_label}  Theme: {theme.name[0]}", th["dim"], self.f_sm)

    # ── piece stats overlay (press S to toggle) ───────────────────────────────

    def draw_piece_stats(self, gs: GameState):
        overlay = pygame.Surface((B_W, B_H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 200))
        self.surf.blit(overlay, (BX, 0))

        th    = self.th
        px    = BX + 12
        y     = 20
        self._center_text("PIECE STATISTICS", self.f_big, (200, 200, 255),
                           y, ox=BX, w=B_W)
        y += 32

        headers = ["PIECE", "PLACED", "SPINS", "RATE"]
        col_w   = B_W // len(headers)
        for i, h in enumerate(headers):
            s = self.f_sm.render(h, True, th["dim"])
            self.surf.blit(s, (BX + i * col_w + 4, y))
        y += 18
        pygame.draw.line(self.surf, th["div"], (BX + 4, y), (BX + B_W - 4, y))
        y += 6

        order = sorted(PieceType, key=lambda p: -gs.piece_stats[p]["placed"])
        for pt in order:
            st = gs.piece_stats[pt]
            placed = st["placed"]
            spins  = st["spins"]
            rate   = f"{spins/placed*100:.0f}%" if placed else "—"
            row_data = [pt.name, str(placed), str(spins), rate]
            pc = th["pieces"][pt]
            for i, val in enumerate(row_data):
                col = pc if i == 0 else th["text"]
                s   = self.f_med.render(val, True, col)
                self.surf.blit(s, (BX + i * col_w + 4, y))
            y += 24

        self._center_text("[S] to close", self.f_sm, th["dim"],
                          B_H - 24, ox=BX, w=B_W)

    # ── overlays ─────────────────────────────────────────────────────────────

    def draw_paused(self):
        self._center_text("PAUSED", self.f_pop, (255, 200, 40),
                          B_H // 2 - 18, ox=BX, w=B_W)
        self._center_text("SPACE to resume", self.f_sm, self.th["dim"],
                          B_H // 2 + 22, ox=BX, w=B_W)

    def draw_game_over(self, gs: GameState):
        s = pygame.Surface((B_W, B_H), pygame.SRCALPHA)
        s.fill((0, 0, 0, 170))
        self.surf.blit(s, (BX, 0))
        self._center_text("GAME OVER", self.f_pop, (240, 60, 60),
                          B_H // 2 - 50, ox=BX, w=B_W)
        self._draw_end_stats(gs, B_H // 2)

    def draw_finished(self, gs: GameState):
        s = pygame.Surface((B_W, B_H), pygame.SRCALPHA)
        s.fill((0, 0, 0, 170))
        self.surf.blit(s, (BX, 0))
        if gs.mode == Mode.SPRINT:
            self._center_text("SPRINT DONE!", self.f_pop, (80, 255, 150),
                               B_H // 2 - 50, ox=BX, w=B_W)
            self._center_text(fmt_time(gs.elapsed()), self.f_combo,
                              (255, 255, 100), B_H // 2, ox=BX, w=B_W)
        else:
            self._center_text("TIME'S UP!", self.f_pop, (255, 200, 60),
                               B_H // 2 - 50, ox=BX, w=B_W)
            self._draw_end_stats(gs, B_H // 2)
        self._center_text("R = restart", self.f_sm, self.th["dim"],
                          B_H // 2 + 100, ox=BX, w=B_W)

    def _draw_end_stats(self, gs, y0):
        stats = [
            f"Attack  {gs.attack}",
            f"Lines   {gs.lines}",
            f"Spins   {gs.spin_count}/{gs.pieces}",
            f"ATK/PC  {gs.attack/max(gs.pieces,1):.2f}",
        ]
        for i, st in enumerate(stats):
            self._center_text(st, self.f_med, self.th["text"],
                               y0 + i * 22, ox=BX, w=B_W)


# ─────────────────────────────────────────────────────────────────────────────
# Speed table
# ─────────────────────────────────────────────────────────────────────────────

SPEEDS = [
    ("0.1×", 3.00),
    ("0.25×",1.20),
    ("0.5×", 0.60),
    ("1×",   0.30),
    ("2×",   0.15),
    ("4×",   0.07),
    ("8×",   0.035),
    ("MAX",  0.0),
]
DEFAULT_SPEED = 3   # "1×"


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def run():
    pygame.init()
    pygame.display.set_caption("MochBot All-Spin Simulation")
    screen  = pygame.display.set_mode((WIN_W, WIN_H))
    clock   = pygame.time.Clock()

    bot      = AllSpinBot(AllSpinWeights())
    mode     = Mode.ENDLESS
    theme    = Theme.DARK
    themes   = list(Theme)
    gs       = GameState(mode)
    renderer = Renderer(screen, theme)

    speed_idx   = DEFAULT_SPEED
    paused      = False
    show_stats  = False
    last_move   = time.time()
    decision    = None

    def new_decision():
        nonlocal decision
        if gs.game_over or gs.finished:
            return
        decision = bot.find_best_move(
            gs.board, gs.current(), gs.next_pieces(),
            gs.hold, gs.b2b, gs.combo,
        )

    def restart(new_mode=None):
        nonlocal gs, decision, last_move, paused, show_stats
        if new_mode is not None:
            nonlocal mode
            mode = new_mode
        gs        = GameState(mode)
        paused    = False
        show_stats = False
        last_move = time.time()
        new_decision()

    # pre-compute first decision
    new_decision()

    running = True
    while running:
        clock.tick(FPS)
        speed_label, delay = SPEEDS[speed_idx]

        # ── events ───────────────────────────────────────────────────────────
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False

            elif ev.type == pygame.KEYDOWN:
                k = ev.key

                if k in (pygame.K_q, pygame.K_ESCAPE):
                    running = False

                elif k == pygame.K_SPACE:
                    if not (gs.game_over or gs.finished):
                        paused = not paused

                elif k == pygame.K_r:
                    restart()

                elif k == pygame.K_1:
                    restart(Mode.ENDLESS)
                elif k == pygame.K_2:
                    restart(Mode.SPRINT)
                elif k == pygame.K_3:
                    restart(Mode.BLITZ)

                elif k == pygame.K_t:
                    theme = themes[(themes.index(theme) + 1) % len(themes)]
                    renderer.theme = theme

                elif k == pygame.K_s:
                    show_stats = not show_stats

                elif k in (pygame.K_UP, pygame.K_PLUS, pygame.K_EQUALS):
                    speed_idx = min(speed_idx + 1, len(SPEEDS) - 1)

                elif k in (pygame.K_DOWN, pygame.K_MINUS):
                    speed_idx = max(speed_idx - 1, 0)

        # ── bot step ─────────────────────────────────────────────────────────
        gs.tick_garbage()

        if not paused and not gs.game_over and not gs.finished:
            # Blitz: auto-finish when time is up
            if gs.mode == Mode.BLITZ and gs.started and gs.blitz_remaining() <= 0:
                gs.finished = True
                gs.end_time = time.time()
                gs.anims.append(Anim("finish", time.time(), 99))

            elif decision is not None and time.time() - last_move >= delay:
                gs.apply(decision)
                last_move = time.time()
                new_decision()

        # Prune expired anims
        gs.anims = [a for a in gs.anims if not a.done() or a.kind == "finish"]

        # ── draw ─────────────────────────────────────────────────────────────
        renderer.draw_background()
        renderer.draw_garbage_strip(gs)
        renderer.draw_board(gs.board)

        if decision and not gs.game_over and not gs.finished:
            renderer.draw_ghost(gs.board, decision.placement)
            renderer.draw_active_piece(decision.placement)

        renderer.draw_board_anims(gs)
        renderer.draw_popups(gs)
        renderer.draw_panel(gs, mode, speed_label, theme, themes)

        if show_stats:
            renderer.draw_piece_stats(gs)
        elif gs.game_over:
            renderer.draw_game_over(gs)
        elif gs.finished:
            renderer.draw_finished(gs)
        elif paused:
            renderer.draw_paused()

        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    run()
