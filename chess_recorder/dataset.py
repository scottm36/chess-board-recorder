"""Labeled square-crop capture for a future occupancy classifier.

The recorder already knows the true position at every settled
observation, so each game labels its own training data for free:
64 square crops per position, each labeled empty / white / black
(plus the exact piece, for a later 13-class model).

Layout under the dataset root (default ``dataset/``, gitignored):

    dataset/
      labels.jsonl            one row per square crop, append-only
      <session>/ply000/board.png     full warped board (re-slice later)
      <session>/ply000/e4.png        ... 64 full-square crops
      <session>/ply001/...

Crops are full squares (no inset) so a classifier sees the same
pixels the differ sees, edges included; board.png is kept so crops
can be regenerated with a different inset without replaying games.
"""
from __future__ import annotations

import datetime
import json
import pathlib

import chess
import numpy as np

from .board import slice_squares


def square_color(square: str) -> str:
    """'light' or 'dark' -- a1 is a dark square, h1 is light."""
    file_idx = ord(square[0]) - ord("a")
    rank_idx = int(square[1]) - 1
    return "dark" if (file_idx + rank_idx) % 2 == 0 else "light"


def square_label(board: chess.Board, square: str) -> dict:
    """Occupancy + piece label for one square in a known position."""
    piece = board.piece_at(chess.parse_square(square))
    if piece is None:
        return {"label": "empty", "piece": None}
    return {
        "label": "white" if piece.color == chess.WHITE else "black",
        "piece": piece.symbol(),  # 'P'..'K' white, 'p'..'k' black
    }


class DatasetCapture:
    """Save labeled crops for each new position in one game/session."""

    def __init__(self, root: str | pathlib.Path = "dataset",
                 session: str | None = None):
        self.root = pathlib.Path(root)
        self.session = session or datetime.datetime.now().strftime(
            "%Y%m%d-%H%M%S")
        self._seen_fens: set[str] = set()
        self.positions = 0

    def capture(self, warped_board_img: np.ndarray, board: chess.Board,
                source: str = "move") -> pathlib.Path | None:
        """Save crops for `board` as seen in `warped_board_img`.

        Returns the position directory, or None if this exact position
        was already captured this session (periodic re-observation
        would otherwise flood the dataset with duplicates).
        """
        fen = board.fen()
        if fen in self._seen_fens:
            return None
        import cv2  # local: only capture needs an image writer

        ply = len(board.move_stack)
        pos_dir = self.root / self.session / f"ply{ply:03d}"
        pos_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pos_dir / "board.png"), warped_board_img)

        rows = []
        for square, crop in sorted(
                slice_squares(warped_board_img, inset=0.0).items()):
            rel = f"{self.session}/ply{ply:03d}/{square}.png"
            cv2.imwrite(str(self.root / rel), crop)
            rows.append({
                "session": self.session,
                "ply": ply,
                "fen": fen,
                "square": square,
                "square_color": square_color(square),
                "source": source,  # baseline | move | manual
                "path": rel,
                **square_label(board, square),
            })
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "labels.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        self._seen_fens.add(fen)
        self.positions += 1
        return pos_dir
