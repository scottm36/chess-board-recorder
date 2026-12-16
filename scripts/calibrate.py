"""One-time calibration: click the 4 outer board corners, save corners.json.

Usage:  python scripts/calibrate.py [camera_index]
With no index it uses the pick saved by scripts/find_camera.py.
Click in this order: a1 corner, h1 corner, h8 corner, a8 corner
(the outer corners of those squares, from White's side of the board).
Keys: u undo last click, p save snapshot.jpg (handy for tuning),
q quit without saving.
"""
import json
import sys

import cv2

sys.path.insert(0, '.')
from chess_recorder.camera import describe, open_camera, resolve_camera_index

LABELS = ["a1", "h1", "h8", "a8"]
points: list[tuple[int, int]] = []


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
        points.append((x, y))
        print(f"{LABELS[len(points) - 1]}: ({x}, {y})")


def main() -> None:
    camera = resolve_camera_index(sys.argv[1] if len(sys.argv) > 1 else None)
    try:
        cap = open_camera(camera)
    except RuntimeError as e:
        raise SystemExit(str(e))
    print(f"camera {camera}: {describe(cap)}")
    cv2.namedWindow("calibrate")
    cv2.setMouseCallback("calibrate", on_click)
    while len(points) < 4:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("camera read failed")
        for p in points:
            cv2.circle(frame, p, 6, (0, 0, 255), -1)
        cv2.putText(
            frame, f"click {LABELS[len(points)]} corner",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
        )
        cv2.imshow("calibrate", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return
        if key == ord("u") and points:
            print(f"undid {LABELS[len(points) - 1]}: {points.pop()}")
        if key == ord("p"):
            cv2.imwrite("snapshot.jpg", frame)
            print("saved snapshot.jpg")
    cap.release()
    cv2.destroyAllWindows()
    with open("corners.json", "w") as f:
        json.dump(points, f)
    print("saved corners.json:", points)


if __name__ == "__main__":
    main()
