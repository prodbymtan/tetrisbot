"""
bot_tetrio.py — Entry point for the Tetrio all-spin bot.

Usage
-----
# Run offline demo (no Tetrio account needed):
    python bot_tetrio.py demo

# Connect to Tetrio WebSocket (requires account token + room):
    python bot_tetrio.py play --token TOKEN --room ROOM_ID

# Benchmark the bot engine alone:
    python bot_tetrio.py bench

Options
-------
  demo                  Run a local simulation and print stats
  play                  Connect to TETR.IO and play
  bench                 Measure bot decisions per second

  --token TOKEN         TETR.IO session token (from browser cookies)
  --room  ROOM_ID       Room ID to join
  --pieces N            Number of pieces for demo/bench  [default: 300]
  --beam  N             Beam width for search            [default: 10]
  --depth N             Search depth in pieces           [default: 2]
  --quiet               Suppress per-move output
  --help                Show this message
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from typing import List

# Allow running as `python bot_tetrio.py` from the package root
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ai.all_spin_bot import AllSpinBot, AllSpinWeights, SpinPlacement
from tetrio.client import OfflineBotRunner, TetrioClient
from core.board import Board
from core.pieces import get_piece_bag, PieceType


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

def cmd_demo(args: argparse.Namespace):
    """Run offline simulation and print statistics."""
    weights = AllSpinWeights()
    bot = AllSpinBot(weights)
    bot.BEAM_WIDTH = args.beam
    bot.LOOKAHEAD  = args.depth

    runner = OfflineBotRunner(bot)
    runner.run(num_pieces=args.pieces, display=not args.quiet)


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def cmd_bench(args: argparse.Namespace):
    """Measure how many decisions per second the bot can make."""
    from ai.all_spin_bot import AllSpinBot, AllSpinWeights

    weights = AllSpinWeights()
    bot = AllSpinBot(weights)
    bot.BEAM_WIDTH = args.beam
    bot.LOOKAHEAD  = args.depth

    board = Board()
    bag: List[PieceType] = []

    # Warm up
    if len(bag) < 14:
        bag.extend(get_piece_bag())
    bot.find_best_move(board, bag[0], bag[1:6], None, False, 0)

    # Bench
    N = args.pieces
    t0 = time.perf_counter()
    for i in range(N):
        if len(bag) < 7:
            bag.extend(get_piece_bag())
        current = bag.pop(0)
        decision = bot.find_best_move(board, current, bag[:5], None, False, 0)
        board.place_piece(decision.placement.to_piece())
        board.clear_lines()
        if board.is_game_over():
            board = Board()

    elapsed = time.perf_counter() - t0
    print(f"Benchmarked {N} decisions in {elapsed:.2f}s  →  {N/elapsed:.0f} decisions/s")


# ---------------------------------------------------------------------------
# Play (WebSocket)
# ---------------------------------------------------------------------------

async def cmd_play_async(args: argparse.Namespace):
    """Connect to Tetrio and play via WebSocket."""
    if not args.token:
        print(
            "ERROR: --token is required for WebSocket mode.\n"
            "Find your session token in the browser:\n"
            "  DevTools → Application → Local Storage → tetr.io → 'tetrio-session'"
        )
        sys.exit(1)

    weights = AllSpinWeights()
    bot = AllSpinBot(weights)
    bot.BEAM_WIDTH = args.beam
    bot.LOOKAHEAD  = args.depth

    client = TetrioClient(token=args.token, bot=bot, think_time=0.05)

    print("Connecting to TETR.IO …")
    await client.connect()

    if args.room:
        await client.join_room(args.room)
    else:
        print("No --room specified. The bot is connected but idle.")
        print("Either specify --room ROOM_ID, or invite the bot from inside Tetrio.")

    print("Bot is running. Press Ctrl+C to stop.")
    try:
        await client.run_bot()
    except KeyboardInterrupt:
        pass
    finally:
        await client.disconnect()
        print("Disconnected.")


def cmd_play(args: argparse.Namespace):
    asyncio.run(cmd_play_async(args))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bot_tetrio",
        description="All-spin Tetrio bot (mochbot style)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    sub = p.add_subparsers(dest="command")

    # ----- demo -----
    demo_p = sub.add_parser("demo", help="Run offline simulation")
    demo_p.add_argument("--pieces", type=int, default=300)
    demo_p.add_argument("--beam",   type=int, default=10)
    demo_p.add_argument("--depth",  type=int, default=2)
    demo_p.add_argument("--quiet",  action="store_true")

    # ----- bench -----
    bench_p = sub.add_parser("bench", help="Measure decisions/second")
    bench_p.add_argument("--pieces", type=int, default=200)
    bench_p.add_argument("--beam",   type=int, default=10)
    bench_p.add_argument("--depth",  type=int, default=2)

    # ----- play -----
    play_p = sub.add_parser("play", help="Connect to TETR.IO WebSocket")
    play_p.add_argument("--token", default="",  help="TETR.IO session token")
    play_p.add_argument("--room",  default="",  help="Room ID to join")
    play_p.add_argument("--beam",  type=int, default=10)
    play_p.add_argument("--depth", type=int, default=2)

    return p


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.command == "demo":
        cmd_demo(args)
    elif args.command == "bench":
        cmd_bench(args)
    elif args.command == "play":
        cmd_play(args)
    else:
        parser.print_help()
        sys.exit(0)


if __name__ == "__main__":
    main()
