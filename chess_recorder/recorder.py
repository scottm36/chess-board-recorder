"""GameRecorder: feed it settled, warped board images; get moves + PGN."""
from __future__ import annotations

from dataclasses import dataclass, field

import chess
import chess.pgn
import numpy as np

from .board import changed_squares, slice_squares
from .infer import expected_changed_squares, infer_moves_ranked, infer_moves_tolerant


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
        self._castle_pending: tuple[chess.Move, int] | None = None
        self._no_match_streak: tuple[frozenset, int] | None = None
        self._reference_stack: list = []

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
        # Castling is two physical piece moves. If only the rook (or
        # king) half has landed and castling is legal, hold instead
        # of applying the rook move -- the king half usually follows
        # within a second or two. If nothing more changes after a
        # few observations, it really was just a rook/king move.
        castle = self._castle_partial(changed)
        if castle is not None:
            rook_move, castle_move = castle
            if self._castle_pending and self._castle_pending[0] == rook_move:
                count = self._castle_pending[1] + 1
            else:
                count = 1
            if count < 4:
                self._castle_pending = (rook_move, count)
                return Observation(
                    status="pending_castle",
                    candidates=[castle_move, rook_move],
                    changed=changed, scores=scores)
            self._castle_pending = None
            san = self.board.san(rook_move)
            self._apply(rook_move, warped_board_img)
            return Observation(status="move", move=rook_move, san=san,
                               changed=changed, scores=scores)
        self._castle_pending = None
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
        if not candidates and len(changed) <= 12:
            # Lighting/shadow fallback: many spurious squares (a whole
            # file in shadow) defeat the extra-square cap even when
            # the real move's squares scored strongest. Capped at 12
            # changed squares: beyond that it is a hand in frame or an
            # exposure swing, and accepting would baseline a
            # contaminated frame and desync the next move.
            candidates = infer_moves_ranked(self.board, scores, self.threshold, changed)
        if len(candidates) == 1:
            self._no_match_streak = None
            san = self.board.san(candidates[0])
            self._apply(candidates[0], warped_board_img)
            return Observation(
                status="move", move=candidates[0], san=san,
                changed=changed, scores=scores,
            )
        status = "ambiguous" if candidates else "no_match"
        if status == "no_match":
            # Persistent identical no_match = baseline no longer
            # matches the board (missed move, nudged piece, shadow
            # baked in). After ~10 stable observations, re-baseline
            # to the current board so the NEXT move can read cleanly
            # instead of cascading. The missed move itself can still
            # be entered with apply()/manual entry.
            key = frozenset(changed)
            if self._no_match_streak and self._no_match_streak[0] == key:
                count = self._no_match_streak[1] + 1
            else:
                count = 1
            self._no_match_streak = (key, count)
            if count >= 10:
                self._no_match_streak = None
                self.set_reference(warped_board_img)
                return Observation(status="rebaselined", changed=changed,
                                   scores=scores)
        else:
            self._no_match_streak = None
        return Observation(
            status=status, candidates=candidates, changed=changed, scores=scores
        )

    def _castle_partial(self, changed: set[str]):
        """(piece_move, castle_move) if `changed` is half a castle."""
        for move in self.board.legal_moves:
            if not self.board.is_castling(move):
                continue
            expected = expected_changed_squares(self.board, move)
            if changed < expected and len(changed) == 2:
                for piece_move in self.board.legal_moves:
                    if (not self.board.is_castling(piece_move)
                            and expected_changed_squares(self.board, piece_move) == changed):
                        return piece_move, move
        return None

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
        self._reference_stack.append(self._reference)
        self._node = self._node.add_variation(move)
        self.board.push(move)
        self.set_reference(warped_board_img)

    def undo(self, warped_board_img) -> str | None:
        """Take back the last recorded move; re-baseline to current.

        For a misread move (e.g. Rg1 invented from shadow clearing):
        undo it, then enter the real move with apply()/manual entry.
        """
        if not self.board.move_stack:
            return None
        moves = list(self.board.move_stack)[:-1]
        fen = self.game.headers.get("FEN", chess.STARTING_FEN)
        self.board = chess.Board(fen)
        self.game = chess.pgn.Game()
        self.game.setup(self.board)
        self._node = self.game
        for move in moves:
            self._node = self._node.add_variation(move)
            self.board.push(move)
        self._castle_pending = None
        # Restore the baseline from before the undone move, so the
        # current board can be re-evaluated against legal moves.
        self._reference = (self._reference_stack.pop()
                           if self._reference_stack else None)
        if self._reference is None:
            self.set_reference(warped_board_img)
        return self.board.fen()

    def undo_and_recheck(self, warped_board_img) -> Observation:
        """Undo the last (wrong) move, then re-infer from the board.

        The current board image is compared against the baseline
        from before the wrong move and matched against legal moves
        -- so if b3 was recorded but Nc3 was played, undo finds Nc3
        on its own. Falls back to no_match (manual entry) if the
        board still does not match a legal move.
        """
        if self.undo(warped_board_img) is None:
            return Observation(status="no_change")
        return self.observe(warped_board_img)

    def parse_manual(self, text: str) -> chess.Move:
        """Parse manual entry forgivingly: Nc3, nc3, b1c3, O-O, o-o."""
        text = text.strip()
        candidates = [text, text.capitalize(),
                      text[0].upper() + text[1:] if text else text,
                      text.replace("0", "O").upper() if set(text) <= set("0-oO") else text]
        for cand in candidates:
            try:
                return self.board.parse_san(cand)
            except ValueError:
                pass
        return chess.Move.from_uci(text.lower())

    def fix_move(self, from_square: str, to_square: str,
                 warped_board_img) -> str:
        """Manually correct the position by moving a piece.

        Fix mode for misreads: move any piece to any square
        (capture whatever is there), flip the turn, and re-baseline
        to the current board image. The PGN keeps the recorded
        moves; the corrected position becomes the new truth.
        Returns a description of the correction.
        """
        board = self.board.copy()
        piece = board.remove_piece_at(chess.parse_square(from_square))
        if piece is None:
            raise ValueError(f"no piece on {from_square}")
        board.remove_piece_at(chess.parse_square(to_square))
        board.set_piece_at(chess.parse_square(to_square), piece)
        board.turn = not board.turn
        board.clear_stack()
        self.board = board
        self._castle_pending = None
        self._no_match_streak = None
        self.set_reference(warped_board_img)
        return f"{piece.symbol()} {from_square}->{to_square}"

    def pgn(self) -> str:
        return str(self.game)
