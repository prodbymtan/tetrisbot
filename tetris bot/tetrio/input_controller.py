"""
Keyboard input controller for Tetrio.

Converts MoveDecision objects (from AllSpinBot) into sequences of key
presses and executes them via pynput at the correct timing.

Timing constants match TETR.IO defaults:
  DAS  = 133 ms  (delayed auto shift)
  ARR  = 10  ms  (auto-repeat rate)
  SDF  = 5       (soft-drop factor: 1/5 of gravity)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from ..core.pieces import PieceType, Position
from ..ai.all_spin_bot import MoveDecision, SpinPlacement

try:
    from pynput.keyboard import Controller as _KbController, Key as _Key
    _PYNPUT_AVAILABLE = True
except ImportError:
    _PYNPUT_AVAILABLE = False


# ---------------------------------------------------------------------------
# Key bindings (Tetrio defaults)
# ---------------------------------------------------------------------------

DEFAULT_BINDINGS = {
    "left":        "left",      # pynput Key.left
    "right":       "right",
    "soft_drop":   "down",
    "hard_drop":   "space",
    "rotate_cw":   "x",
    "rotate_ccw":  "z",
    "rotate_180":  "a",         # configurable in Tetrio
    "hold":        "c",
    "sonic_drop":  "down",
}


# ---------------------------------------------------------------------------
# Move planner: MoveDecision → key sequence
# ---------------------------------------------------------------------------

@dataclass
class KeyPress:
    """A single key event with timing."""
    key: str          # key name string (see DEFAULT_BINDINGS)
    delay_before: float = 0.0   # seconds to wait before pressing


def plan_inputs(
    placement: SpinPlacement,
    spawn_x: int = 3,
    spawn_rotation: int = 0,
    use_hold: bool = False,
) -> List[KeyPress]:
    """
    Compute a minimal key sequence to achieve the given placement.

    Sequence:
      1. (Optional) hold swap
      2. Rotate to target rotation
      3. Translate to target x
      4. Hard drop
    """
    keys: List[KeyPress] = []

    if use_hold:
        keys.append(KeyPress("hold", delay_before=0.02))

    # --- Rotation ---
    rot_diff = (placement.rotation - spawn_rotation) % 4
    if rot_diff == 1:
        keys.append(KeyPress("rotate_cw"))
    elif rot_diff == 3:
        keys.append(KeyPress("rotate_ccw"))
    elif rot_diff == 2:
        # 180° rotation (or two CW)
        keys.append(KeyPress("rotate_180"))

    # --- Horizontal movement ---
    dx = placement.x - spawn_x
    direction = "left" if dx < 0 else "right"
    for i in range(abs(dx)):
        # First press has DAS delay baked in; subsequent are ARR
        delay = 0.01 if i > 0 else 0.02
        keys.append(KeyPress(direction, delay_before=delay))

    # --- Hard drop ---
    keys.append(KeyPress("hard_drop", delay_before=0.02))

    return keys


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class InputController:
    """
    Executes key sequences on the active window via pynput.

    Usage:
        ctrl = InputController()
        ctrl.execute_move(decision)
    """

    # Timing constants (seconds)
    KEY_PRESS_DURATION = 0.030   # how long to hold each key
    BETWEEN_KEYS_DELAY = 0.015   # extra gap between key actions

    def __init__(self, bindings: dict = None):
        self.bindings = bindings or DEFAULT_BINDINGS
        self._kb: Optional[object] = None
        if _PYNPUT_AVAILABLE:
            self._kb = _KbController()

    def execute_move(self, decision: MoveDecision) -> bool:
        """
        Execute the key sequence for a MoveDecision.
        Returns True on success, False if pynput is unavailable.
        """
        if not _PYNPUT_AVAILABLE or self._kb is None:
            print("[InputController] pynput not available – printing moves only")
            self._print_move(decision)
            return False

        keys = plan_inputs(
            decision.placement,
            spawn_x=3,
            spawn_rotation=0,
            use_hold=decision.use_hold,
        )
        decision.inputs = [k.key for k in keys]

        for kp in keys:
            if kp.delay_before > 0:
                time.sleep(kp.delay_before)
            self._press(kp.key)

        return True

    def _press(self, action: str):
        """Press and release a single key."""
        physical = self.bindings.get(action, action)
        key = self._resolve_key(physical)
        self._kb.press(key)
        time.sleep(self.KEY_PRESS_DURATION)
        self._kb.release(key)
        time.sleep(self.BETWEEN_KEYS_DELAY)

    def _resolve_key(self, name: str):
        """Convert key name string to pynput Key or character."""
        special = {
            "left":  _Key.left,
            "right": _Key.right,
            "down":  _Key.down,
            "up":    _Key.up,
            "space": _Key.space,
            "shift": _Key.shift,
            "ctrl":  _Key.ctrl,
        }
        return special.get(name.lower(), name)

    @staticmethod
    def _print_move(decision: MoveDecision):
        sp = decision.placement
        hold_str = " (hold)" if decision.use_hold else ""
        spin_str = f" [{sp.spin_type}]" if sp.spin_type else ""
        print(
            f"Move{hold_str}: piece={sp.piece_type.name} "
            f"x={sp.x} y={sp.y} rot={sp.rotation}{spin_str} "
            f"atk={decision.attack}"
        )
