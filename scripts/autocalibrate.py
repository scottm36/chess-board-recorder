"""Auto-calibrate from an EMPTY board (no pieces).

Usage: python scripts/autocalibrate.py [camera_index]

Hold the empty board in view. OpenCV finds the 7x7 inner corners,
fits a homography from all 49 points (least squares -- far more
precise than 4 hand clicks, which is why hand calibration drifts
at the edges), and writes corners.json in the same format
calibrate.py produces. Press q to quit without saving.

Orientation: the saved corners assume White's side is at the
BOTTOM of the warped view. After saving, run record.py and check
queen d1 / king e1; if mirrored, rotate the board 180 degrees
(or swap which side you sit on) and re-run.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from chess_recorder import draw_grid, warp_board
from chess_recorder.camera import describe, open_camera, resolve_camera_index

SIZE = 800
CELL = SIZE // 8


def corners_from_inner(inner: np.ndarray) -> list[list[float]]:
    """49 inner-corner points (7x7, row-major) -> outer corners.

    Inner corners sit at warped coordinates 100..700 in both axes.
    Fit homography inner->warped, then invert it to find where the
    warped outer corners (a1, h1, h8, a8) land in frame pixels.
    """
    dst = np.array([[CELL * (c + 1), CELL * (r + 1)]
                    for r in range(7) for c in range(7)], dtype=np.float64)
    src = inner.reshape(-1, 2).astype(np.float64)
    # OpenCV may return the grid in either direction; pick the
    # orientation whose homography maps a1 near a frame corner
    # consistently -- both are tried, caller verifies visually.
    homography, _ = cv2.findHomography(src, dst)
    inverse = np.linalg.inv(homography)
    outer_warped = np.array([[0, SIZE], [SIZE, SIZE], [SIZE, 0], [0, 0]],
                            dtype=np.float64)  # a1 h1 h8 a8
    pts = []
    for x, y in outer_warped:
        v = inverse @ np.array([x, y, 1.0])
        pts.append([float(v[0] / v[2]), float(v[1] / v[2])])
    return pts


def detect_corners(gray):
    """Find 7x7 inner corners, trying harder for oblique angles.

    Works from a side/oblique camera angle, not just overhead:
    perspective is handled by the homography. Attempts: SB
    detector, CLAHE contrast boost, classic detector with
    sub-pixel refinement. Board must be EMPTY -- pieces occlude
    the inner corners the detector needs.
    """
    attempts = [gray, cv2.createCLAHE(clipLimit=2.0).apply(gray)]
    for attempt in attempts:
        found, corners = cv2.findChessboardCornersSB(attempt, (7, 7), None)
        if found:
            return True, corners
    for attempt in attempts:
        found, corners = cv2.findChessboardCorners(
            attempt, (7, 7),
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
                        40, 0.001)
            corners = cv2.cornerSubPix(
                attempt, corners, (11, 11), (-1, -1), criteria)
            return True, corners
    return False, None


def main() -> None:
    camera = resolve_camera_index(sys.argv[1] if len(sys.argv) > 1 else None)
    cap = open_camera(camera)
    print(f"camera {camera}: {describe(cap)}")
    print("Show the EMPTY board. When the warped preview grid sits "
          "on the square boundaries with a1 bottom-left, press s to "
          "save. f flips orientation 180 degrees. q quits.")
    flipped = False
    last = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = detect_corners(gray)
        if found:
            cv2.drawChessboardCorners(frame, (7, 7), corners, found)
            pts = corners_from_inner(corners)
            if flipped:  # rotate 180: a1<->h8, h1<->a8
                pts = [pts[2], pts[3], pts[0], pts[1]]
            last = pts
            preview = draw_grid(warp_board(frame, pts))
            scale = frame.shape[0] / preview.shape[0]
            preview = cv2.resize(preview, None, fx=scale, fy=scale)
            frame = np.hstack([frame, preview])
        cv2.imshow("autocalibrate (empty board) + warped preview", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("f"):
            flipped = not flipped
        if key == ord("s") and last is not None:
            with open("corners.json", "w") as f:
                json.dump([[round(x), round(y)] for x, y in last], f)
            print(f"saved corners.json: "
                  f"{[[round(x), round(y)] for x, y in last]}")
            print("Verify in record.py: queen d1, king e1.")
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
