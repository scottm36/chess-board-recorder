"""Post-game Stockfish analysis of a recorded PGN.

For each move: engine eval before/after (White's perspective),
centipawn loss for the mover, a rough classification, and the
engine's preferred move when the played move lost ground.
"""
from __future__ import annotations

import io
import shutil
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine
import chess.pgn

COMMON_PATHS = ["/opt/homebrew/bin/stockfish", "/usr/local/bin/stockfish",
                "/usr/bin/stockfish"]


def find_stockfish(explicit: str | None = None) -> str | None:
    if explicit:
        return explicit if Path(explicit).exists() else None
    found = shutil.which("stockfish")
    if found:
        return found
    for path in COMMON_PATHS:
        if Path(path).exists():
            return path
    return None


def classify(cp_loss: int) -> str:
    if cp_loss < 20:
        return "best/good"
    if cp_loss < 60:
        return "inaccuracy"
    if cp_loss < 150:
        return "mistake"
    return "blunder"


@dataclass
class MoveReport:
    number: int
    color: str          # "White" / "Black"
    san: str
    eval_before: int    # centipawns, White perspective
    eval_after: int
    cp_loss: int
    label: str
    best_san: str | None


def _eval_cp(info: dict, board: chess.Board) -> int:
    score = info["score"].white()
    if score.is_mate():
        mate = score.mate()
        return 10000 if mate > 0 else -10000
    return score.score()


def analyze_game(game: chess.pgn.Game, engine_path: str,
                 depth: int = 14) -> list[MoveReport]:
    board = game.board()
    reports: list[MoveReport] = []
    with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
        limit = chess.engine.Limit(depth=depth)
        info = engine.analyse(board, limit)
        eval_before = _eval_cp(info, board)
        best_move = info["pv"][0] if info.get("pv") else None
        for move in game.mainline_moves():
            color = "White" if board.turn == chess.WHITE else "Black"
            number = board.fullmove_number
            san = board.san(move)
            best_san = board.san(best_move) if best_move else None
            board.push(move)
            info = engine.analyse(board, limit)
            eval_after = _eval_cp(info, board)
            # Loss from the mover's perspective.
            if color == "White":
                cp_loss = max(0, eval_before - eval_after)
            else:
                cp_loss = max(0, eval_after - eval_before)
            reports.append(MoveReport(
                number=number, color=color, san=san,
                eval_before=eval_before, eval_after=eval_after,
                cp_loss=cp_loss, label=classify(cp_loss),
                best_san=best_san if cp_loss >= 60 else None,
            ))
            eval_before = eval_after
            best_move = info["pv"][0] if info.get("pv") else None
    return reports


def format_report(reports: list[MoveReport]) -> str:
    lines = []
    for r in reports:
        dots = "." if r.color == "White" else "..."
        line = (f"{r.number}{dots} {r.san:<8} eval {r.eval_after / 100:+.2f}  "
                f"loss {r.cp_loss:>4}cp  {r.label}")
        if r.best_san and r.best_san != r.san:
            line += f"  (best: {r.best_san})"
        lines.append(line)
    for color in ("White", "Black"):
        losses = [r.cp_loss for r in reports if r.color == color]
        if losses:
            avg = sum(losses) / len(losses)
            blunders = sum(1 for r in reports
                           if r.color == color and r.label == "blunder")
            lines.append(f"{color}: avg loss {avg:.0f}cp, blunders {blunders}")
    return "\n".join(lines)


def analyze_pgn_text(pgn_text: str, engine_path: str,
                     depth: int = 14) -> str:
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        raise ValueError("no game found in PGN")
    return format_report(analyze_game(game, engine_path, depth))
