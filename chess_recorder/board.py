"""Board geometry and change detection.

Core idea: we never classify pieces. We slice a perspective-corrected
board image into 64 squares and ask which squares changed since the
last settled position. Chess legality (see infer.py) does the rest.

Orientation convention: the warped board image has White's back rank
(rank 1) at the BOTTOM and the a-file on the LEFT, i.e. the view from
White's side. Calibrate corners in that order: a1, h1, h8, a8.
"""
from __future__ import annotations

import numpy as np

FILES = "abcdefgh"


def square_name(file_idx: int, rank_idx: int) -> str:
    """file_idx 0=a..7=h, rank_idx 0=rank1..7=rank8 -> 'e4'."""
    return f"{FILES[file_idx]}{rank_idx + 1}"


def warp_board(frame: np.ndarray, corners, size: int = 800) -> np.ndarray:
    """Perspective-correct `frame` to a square top-down board image.

    corners: 4 (x, y) points in frame pixels, ordered a1, h1, h8, a8
    (the outer corners of those squares). Requires opencv-python.
    """
    import cv2  # local import so the rest of the module needs only numpy

    src = np.array(corners, dtype=np.float32)
    # a1 bottom-left, h1 bottom-right, h8 top-right, a8 top-left
    dst = np.array(
        [[0, size], [size, size], [size, 0], [0, 0]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (size, size))


def draw_grid(board_img: np.ndarray) -> np.ndarray:
    """Copy of a warped board with the 8x8 grid + coordinates drawn.

    Display only -- never feed this to change detection. If the drawn
    lines sit exactly on the real square boundaries and a1/h8 labels
    land on the right corners, calibration is correct. Partial squares
    at the edges mean the clicked corners were inside the playing area
    (or the board does not fit in the camera frame).
    """
    import cv2

    out = board_img.copy()
    size = out.shape[0]
    cell = size // 8
    for i in range(9):
        pos = min(i * cell, size - 1)
        cv2.line(out, (pos, 0), (pos, size - 1), (0, 0, 255), 2)
        cv2.line(out, (0, pos), (size - 1, pos), (0, 0, 255), 2)
    for col in range(8):
        for row in range(8):
            label = square_name(col, 7 - row)
            cv2.putText(out, label, (col * cell + 6, row * cell + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return out


def slice_squares(board_img: np.ndarray, inset: float = 0.18) -> dict[str, np.ndarray]:
    """Cut a warped square board image into 64 square patches.

    `inset` trims that fraction from each edge of every square, which
    keeps neighbouring pieces and grid lines out of the comparison.
    """
    h, w = board_img.shape[:2]
    if h != w or h % 8 != 0:
        raise ValueError(f"expected square image divisible by 8, got {w}x{h}")
    cell = h // 8
    pad = int(cell * inset)
    squares: dict[str, np.ndarray] = {}
    for row in range(8):  # row 0 = top of image = rank 8
        rank_idx = 7 - row
        for col in range(8):  # col 0 = a-file
            y0, x0 = row * cell + pad, col * cell + pad
            y1, x1 = (row + 1) * cell - pad, (col + 1) * cell - pad
            squares[square_name(col, rank_idx)] = board_img[y0:y1, x0:x1]
    return squares


def _gray(patch: np.ndarray) -> np.ndarray:
    if patch.ndim == 3:
        return patch.mean(axis=2)
    return patch.astype(float)


def square_diff_scores(
    before: dict[str, np.ndarray], after: dict[str, np.ndarray]
) -> dict[str, float]:
    """Mean absolute brightness change per square (0-255 scale).

    Raises ValueError if the two dicts don't cover the same squares
    with same-shaped patches, instead of a cryptic broadcasting error
    or silently wrong scores.
    """
    if set(before) != set(after):
        missing = sorted(set(before) ^ set(after))
        raise ValueError(f"square sets differ; mismatched squares: {missing}")
    for name in before:
        if before[name].shape != after[name].shape:
            raise ValueError(
                f"patch shape mismatch on {name}: "
                f"{before[name].shape} vs {after[name].shape}"
            )
    # Global exposure correction: auto-exposure swings shift every
    # square's brightness together (seen live: 50+ scores on untouched
    # squares, whole board flagged changed). Estimate the common
    # offset as the median per-square mean shift and remove it, so
    # scores reflect piece movement, not camera gain.
    grays_before = {name: _gray(before[name]) for name in before}
    grays_after = {name: _gray(after[name]) for name in before}
    offset = float(np.median([
        grays_after[name].mean() - grays_before[name].mean()
        for name in before
    ]))
    return {
        name: float(np.abs(grays_before[name] - (grays_after[name] - offset)).mean())
        for name in before
    }


def changed_squares(
    before: dict[str, np.ndarray],
    after: dict[str, np.ndarray],
    threshold: float = 12.0,
) -> tuple[set[str], dict[str, float]]:
    """Squares whose change score clears `threshold`, plus all scores.

    Tune threshold on your board/lighting: wood-on-wood under diffuse
    light usually gives a clear gap between 'piece moved' and noise.
    Print the scores for a few test moves before trusting a value.
    """
    scores = square_diff_scores(before, after)
    return {name for name, s in scores.items() if s >= threshold}, scores
