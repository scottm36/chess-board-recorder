"""GameRecorder: feed it settled, warped board images; get moves + PGN."""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import chess.pgn
import numpy as np

from .board import changed_squares, slice_squares
from .infer import infer_moves_tolerant


@dataclass
class Observation:
    status: str  # "move" | "ambiguous" | "no_match" | "no_change"
    move: chess.Move | None = None
    san: str | None = None
    candidates: list[chess.Move] = field(default_factory=list)
    changed: set[str] = field(default_factory=set)
    scores: dict[str, float] = field(default_factory=dict)


class GameRecorder:
    def __init__(self, threshold: float = 12.0, fen: str = chess.STARTING_FEN):
        self.board = chess.Board(fen)
        self.threshold = threshold
        self._reference: dict[str, np.ndarray] | None = None
        self.game = chess.pgn.Game()
        self.game.setup(self.board)
        self._node = self.game

    def set_reference(self, warped_board_img: np.ndarray) -> None:
        """Snapshot the current position as the comparison baseline."""
        self._reference = slice_squares(warped_board_img)

    def observe(self, warped_board_img: np.ndarray) -> Observation:
        """Compare a settled board image to the baseline and infer the move.

        Only call this once the image has settled (no hands, stable for
        ~1s). On a unique inferred move it is applied and the baseline
        advances. On ambiguity/no-match nothing is applied, so the UI
        can ask the player and then call apply() with the chosen move.
        """
        if self._reference is None:
            self.set_reference(warped_board_img)
            return Observation(status="no_change")
        current = slice_squares(warped_board_img)
        changed, scores = changed_squares(self._reference, current, self.threshold)
        if not changed:
            return Observation(status="no_change", scores=scores)
        candidates = infer_moves_tolerant(self.board, changed, scores)
        if not candidates:
            # Soft-threshold retry: a dark piece leaving a dark square
            # (or light on light) can score just under the threshold --
            # e.g. ...Nb8-c6 read as changed={c6} with b8 at 9.4 vs a
            # 12.0 threshold. Re-run tolerant inference including
            # near-threshold squares; uniqueness is still required.
            soft = {sq for sq, score in scores.items()
                    if score >= self.threshold * 0.6}
            if soft != changed:
                candidates = infer_moves_tolerant(self.board, soft, scores)
                if len(candidates) == 1:
                    changed = soft
        if len(candidates) == 1:
            san = self.board.san(candidates[0])
            self._apply(candidates[0], warped_board_img)
            return Observation(
                status="move", move=candidates[0], san=san,
                changed=changed, scores=scores,
            )
        status = "ambiguous" if candidates else "no_match"
        return Observation(
            status=status, candidates=candidates, changed=changed, scores=scores
        )

    def apply(self, move: chess.Move, warped_board_img: np.ndarray) -> str:
        """Apply a player-confirmed move (promotion choice / manual fix).

        Raises ValueError if `move` is not legal in the current
        position, so a stale or mis-tapped confirmation can never
        corrupt the board, PGN, or later inference.
        """
        if move not in self.board.legal_moves:
            raise ValueError(
                f"illegal move {move.uci()} in position {self.board.fen()}"
            )
        san = self.board.san(move)
        self._apply(move, warped_board_img)
        return san

    def _apply(self, move: chess.Move, warped_board_img: np.ndarray) -> None:
        self._node = self._node.add_variation(move)
        self.board.push(move)
        self.set_reference(warped_board_img)

    def pgn(self) -> str:
        return str(self.game)
