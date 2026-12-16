"""Live 2D board + move-list side panel, drawn with OpenCV.

Rendered next to the warped camera view in record.py so players can
glance at the laptop and confirm the recorder's position matches the
real board. Pieces are letter discs (K/Q/R/B/N/P): white pieces are
light discs with dark letters, black pieces dark discs with light
letters. The last move's from/to squares are highlighted.
"""
from __future__ import annotations

import chess
import cv2
import numpy as np

PANEL_WIDTH = 440
LIGHT = (181, 217, 240)   # BGR
DARK = (99, 136, 181)
HIGHLIGHT = (80, 200, 120)
BG = (40, 40, 40)
TEXT = (235, 235, 235)
MUTED = (170, 170, 170)


def move_lines(board: chess.Board) -> list[str]:
    """SAN move list as '1. e4 e5' lines."""
    replay = chess.Board()
    sans = []
    for move in board.move_stack:
        sans.append(replay.san(move))
        replay.push(move)
    lines = []
    for i in range(0, len(sans), 2):
        pair = " ".join(sans[i:i + 2])
        lines.append(f"{i // 2 + 1}. {pair}")
    return lines


def render_panel(board: chess.Board, status: str, height: int = 800) -> np.ndarray:
    panel = np.full((height, PANEL_WIDTH, 3), BG, dtype=np.uint8)
    margin = 20
    board_px = PANEL_WIDTH - 2 * margin
    sq = board_px // 8
    last = board.peek() if board.move_stack else None
    highlight = {last.from_square, last.to_square} if last else set()

    for rank in range(8):          # rank 7 (8th) at top
        for file in range(8):
            square = chess.square(file, rank)
            x = margin + file * sq
            y = margin + (7 - rank) * sq
            color = LIGHT if (file + rank) % 2 == 1 else DARK
            if square in highlight:
                color = HIGHLIGHT
            cv2.rectangle(panel, (x, y), (x + sq, y + sq), color, -1)
            piece = board.piece_at(square)
            if piece:
                center = (x + sq // 2, y + sq // 2)
                if piece.color == chess.WHITE:
                    cv2.circle(panel, center, sq // 3, (245, 245, 245), -1)
                    cv2.circle(panel, center, sq // 3, (30, 30, 30), 2)
                    ink = (30, 30, 30)
                else:
                    cv2.circle(panel, center, sq // 3, (30, 30, 30), -1)
                    cv2.circle(panel, center, sq // 3, (220, 220, 220), 2)
                    ink = (245, 245, 245)
                letter = piece.symbol().upper()
                (tw, th), _ = cv2.getTextSize(letter, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.putText(panel, letter, (center[0] - tw // 2, center[1] + th // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, ink, 2, cv2.LINE_AA)

    y = margin + board_px + 34
    turn = "White to move" if board.turn == chess.WHITE else "Black to move"
    if board.is_checkmate():
        turn = "Checkmate"
    elif board.is_stalemate():
        turn = "Stalemate"
    elif board.is_check():
        turn += " (check)"
    cv2.putText(panel, turn, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, TEXT, 2, cv2.LINE_AA)
    y += 30
    cv2.putText(panel, status[:44], (margin, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, MUTED, 1, cv2.LINE_AA)
    y += 36

    lines = move_lines(board)
    # Show the most recent moves that fit.
    max_lines = max(1, (height - y - 10) // 24)
    for line in lines[-max_lines:]:
        cv2.putText(panel, line, (margin, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT, 1, cv2.LINE_AA)
        y += 24
    return panel
