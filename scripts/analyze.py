"""Analyze a recorded game with Stockfish.

Usage:
  python scripts/analyze.py                # latest games/*.pgn
  python scripts/analyze.py games/game-20261216-181500.pgn
  python scripts/analyze.py <pgn> --depth 16 --engine /path/to/stockfish

Install Stockfish on macOS with:  brew install stockfish
"""
import argparse
import pathlib
import sys

sys.path.insert(0, ".")
from chess_recorder.analyze import analyze_pgn_text, find_stockfish


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", nargs="?", help="PGN file (default: latest in games/)")
    parser.add_argument("--depth", type=int, default=14)
    parser.add_argument("--engine", help="path to stockfish binary")
    args = parser.parse_args()

    engine = find_stockfish(args.engine)
    if not engine:
        raise SystemExit(
            "Stockfish not found. Install it with `brew install stockfish` "
            "or pass --engine /path/to/stockfish")

    if args.pgn:
        path = pathlib.Path(args.pgn)
    else:
        games = sorted(pathlib.Path("games").glob("*.pgn"))
        if not games:
            raise SystemExit("No games/*.pgn yet -- record a game first, "
                             "or pass a PGN path.")
        path = games[-1]

    print(f"Analyzing {path} at depth {args.depth} with {engine}\n")
    print(analyze_pgn_text(path.read_text(), engine, args.depth))


if __name__ == "__main__":
    main()
