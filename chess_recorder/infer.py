"""Move inference: changed squares + legal moves -> the move played.

A normal move changes exactly 2 squares (from, to). Captures also
change 2. Castling changes 4 (king + rook). En passant changes 3
(from, to, and the captured pawn's square). Promotion changes 2 but
is ambiguous about the piece, so it returns all promotion options
for the UI to ask about.
"""
from __future__ import annotations

import chess


def expected_changed_squares(board: chess.Board, move: chess.Move) -> set[str]:
    squares = {chess.square_name(move.from_square), chess.square_name(move.to_square)}
    if board.is_castling(move):
        rank = 0 if move.from_square < 8 else 7  # rank 1 or rank 8
        if chess.square_file(move.to_square) == 6:  # kingside: rook h->f
            rook_from, rook_to = chess.square(7, rank), chess.square(5, rank)
        else:  # queenside: rook a->d
            rook_from, rook_to = chess.square(0, rank), chess.square(3, rank)
        squares |= {chess.square_name(rook_from), chess.square_name(rook_to)}
    elif board.is_en_passant(move):
        captured = chess.square(
            chess.square_file(move.to_square), chess.square_rank(move.from_square)
        )
        squares.add(chess.square_name(captured))
    return squares


def infer_moves(board: chess.Board, changed: set[str]) -> list[chess.Move]:
    """Legal moves whose expected changed squares exactly match `changed`.

    Returns [] when nothing fits (knocked piece, hand in frame, misread)
    and >1 only for promotion piece choice. Caller decides how to flag.
    """
    return [
        move
        for move in board.legal_moves
        if expected_changed_squares(board, move) == changed
    ]


def infer_moves_tolerant(
    board: chess.Board,
    changed: set[str],
    scores: dict[str, float] | None = None,
    max_extra: int = 2,
) -> list[chess.Move]:
    """Exact inference, tolerating a few spurious changed squares.

    Real boards produce extra changed squares: a neighbouring piece
    nudged while placing the moved piece, a shadow, auto-exposure
    shift. If no legal move matches `changed` exactly, accept a legal
    move whose expected squares are all in `changed` with at most
    `max_extra` unexplained squares -- but only when that best
    explanation is unique. Otherwise return [] / the exact candidates
    so the caller can flag instead of guessing.
    """
    exact = infer_moves(board, changed)
    if exact:
        return exact
    scores = scores or {}
    ranked = []
    for move in board.legal_moves:
        expected = expected_changed_squares(board, move)
        if expected <= changed:
            extra = changed - expected
            if len(extra) <= max_extra:
                strength = sum(scores.get(sq, 0.0) for sq in expected)
                ranked.append((len(extra), -strength, move))
    if not ranked:
        return []
    ranked.sort(key=lambda item: (item[0], item[1]))
    best = ranked[0]
    # Unique best explanation required: no other move with the same
    # number of unexplained squares.
    if len(ranked) > 1 and ranked[1][0] == best[0]:
        return []
    return [best[2]]


def infer_moves_ranked(board, scores, threshold=12.0, changed=None):
    """Score-ranked fallback for lighting/shadow noise.

    When a shadow or auto-exposure shift marks many squares changed
    (e.g. a whole file), tolerant inference's extra-square cap
    rejects the real move. Rank legal moves by the change scores on
    their expected squares: accept only if every expected square
    cleared the threshold and the best move beats the runner-up by
    a clear margin, so noise alone cannot invent a move.
    """
    ranked = []
    for move in board.legal_moves:
        expected = expected_changed_squares(board, move)
        vals = [scores.get(sq, 0.0) for sq in expected]
        if min(vals) < threshold:
            continue
        if changed:
            extras = [scores.get(sq, 0.0) for sq in changed - expected]
            if extras:
                extras.sort()
                median_extra = extras[len(extras) // 2]
                # Contaminated-baseline guard: if unexplained squares
                # changed as much as the move squares, this is shadow/
                # hand noise clearing, not a clean move reading.
                if min(vals) < 1.5 * median_extra:
                    continue
        ranked.append((sum(vals), move))
    if not ranked:
        return []
    ranked.sort(key=lambda item: -item[0])
    if len(ranked) > 1 and ranked[0][0] < ranked[1][0] * 1.25:
        return []
    return [ranked[0][1]]
