"""Live 2D board + move-list side panel.

Board and pieces match the classic lichess look: tan/brown squares
(#f0d9b5 / #b58863), coordinate border, and the cburnett piece set
(base64-embedded in pieces_data.py so no SVG renderer is needed at
runtime). Falls back to letter discs if decoding fails.
"""
from __future__ import annotations

import base64

import chess
import cv2
import numpy as np

PANEL_WIDTH = 580
LIGHT = (181, 217, 240)   # BGR #f0d9b5
DARK = (99, 136, 181)     # BGR #b58863
HIGHLIGHT = (80, 200, 120)
BG = (40, 40, 40)
TEXT = (235, 235, 235)
MUTED = (170, 170, 170)

_piece_cache: dict[tuple[int, bool, int], np.ndarray] = {}


def move_lines(board: chess.Board) -> list[str]:
    """SAN move list as '1. e4 e5' lines."""
    replay = chess.Board()
    sans = []
    for move in board.move_stack:
        sans.append(replay.san(move))
        replay.push(move)
    return [f"{i // 2 + 1}. {' '.join(sans[i:i + 2])}"
            for i in range(0, len(sans), 2)]


def _piece_rgba(piece: chess.Piece, size: int) -> np.ndarray | None:
    """Bundled cburnett PNG for the piece, resized to `size`, RGBA."""
    key = (piece.piece_type, piece.color, size)
    if key in _piece_cache:
        return _piece_cache[key]
    from .pieces_data import PIECES_PNG_BASE64
    prefix = "w" if piece.color == chess.WHITE else "b"
    encoded = PIECES_PNG_BASE64.get(f"{prefix}{piece.symbol().lower()}")
    if not encoded:
        return None
    raw = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
    rgba = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if rgba is None or rgba.shape[2] != 4:
        return None
    rgba = cv2.cvtColor(rgba, cv2.COLOR_BGRA2RGBA)
    rgba = cv2.resize(rgba, (size, size), interpolation=cv2.INTER_AREA)
    _piece_cache[key] = rgba
    return rgba


def _paste_rgba(base: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
    h, w = rgba.shape[:2]
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    piece_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
    region = base[y:y + h, x:x + w].astype(np.float32)
    base[y:y + h, x:x + w] = (piece_bgr * alpha + region * (1 - alpha)).astype(np.uint8)


def render_panel(board: chess.Board, status: str, height: int = 800) -> np.ndarray:
    panel = np.full((height, PANEL_WIDTH, 3), BG, dtype=np.uint8)
    border = 30
    board_px = PANEL_WIDTH - 2 * border
    sq = board_px // 8
    board_px = sq * 8
    ox = oy = border
    last = board.peek() if board.move_stack else None
    highlight = {last.from_square, last.to_square} if last else set()

    # Coordinate border background.
    cv2.rectangle(panel, (0, 0), (PANEL_WIDTH, oy + board_px + border), DARK, -1)

    for rank in range(8):
        for file in range(8):
            square = chess.square(file, rank)
            x = ox + file * sq
            y = oy + (7 - rank) * sq
            color = LIGHT if (file + rank) % 2 == 1 else DARK
            cv2.rectangle(panel, (x, y), (x + sq, y + sq), color, -1)
            if square in highlight:
                overlay = panel.copy()
                cv2.rectangle(overlay, (x, y), (x + sq, y + sq), HIGHLIGHT, -1)
                cv2.addWeighted(overlay, 0.45, panel, 0.55, 0, panel)
            piece = board.piece_at(square)
            if piece:
                rgba = _piece_rgba(piece, sq)
                if rgba is not None:
                    _paste_rgba(panel, rgba, x, y)
                else:  # letter-disc fallback
                    center = (x + sq // 2, y + sq // 2)
                    fill = (245, 245, 245) if piece.color == chess.WHITE else (30, 30, 30)
                    ink = (30, 30, 30) if piece.color == chess.WHITE else (245, 245, 245)
                    cv2.circle(panel, center, sq // 3, fill, -1)
                    letter = piece.symbol().upper()
                    (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                    cv2.putText(panel, letter, (center[0] - tw // 2, center[1] + th // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv2.LINE_AA)

    # Coordinates: files top/bottom, ranks left/right.
    for file in range(8):
        letter = "abcdefgh"[file]
        x = ox + file * sq + sq // 2 - 5
        cv2.putText(panel, letter, (x, oy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LIGHT, 1, cv2.LINE_AA)
        cv2.putText(panel, letter, (x, oy + board_px + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LIGHT, 1, cv2.LINE_AA)
    for rank in range(8):
        label = str(rank + 1)
        y = oy + (7 - rank) * sq + sq // 2 + 5
        cv2.putText(panel, label, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LIGHT, 1, cv2.LINE_AA)
        cv2.putText(panel, label, (ox + board_px + 8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, LIGHT, 1, cv2.LINE_AA)

    y = oy + board_px + border + 34
    turn = "White to move" if board.turn == chess.WHITE else "Black to move"
    if board.is_checkmate():
        turn = "Checkmate"
    elif board.is_stalemate():
        turn = "Stalemate"
    elif board.is_check():
        turn += " (check)"
    cv2.putText(panel, turn, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT, 2, cv2.LINE_AA)
    y += 30
    cv2.putText(panel, status[:44], (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
    y += 36
    lines = move_lines(board)
    max_lines = max(1, (height - y - 10) // 24)
    shown = lines[-(max_lines * 2):]
    for i, line in enumerate(shown):
        col, row = divmod(i, max_lines)
        cv2.putText(panel, line, (20 + col * 280, y + row * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT, 1, cv2.LINE_AA)
    return panel
