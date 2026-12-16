"""Camera selection + opening, shared by the scripts.

Continuity Camera (iPhone) shows up as an ordinary webcam on macOS, but
its OpenCV index is not guaranteed -- it depends on what else is
attached. So: scripts/find_camera.py lets you pick the right preview
once and saves the index to camera.json; calibrate.py and record.py
then use that saved index unless you pass one explicitly.

Wireless Continuity Camera can also take a few seconds to deliver its
first frame after the phone wakes, so open_camera retries reads for a
warm-up window instead of failing on the first empty read.
"""
import json
import os
import sys
import time

CAMERA_FILE = "camera.json"


def save_camera_index(index: int, path: str = CAMERA_FILE) -> None:
    with open(path, "w") as f:
        json.dump({"camera_index": int(index)}, f)


def load_camera_index(path: str = CAMERA_FILE, default: int = 0) -> int:
    try:
        with open(path) as f:
            return int(json.load(f)["camera_index"])
    except (OSError, ValueError, KeyError, TypeError):
        return default


def resolve_camera_index(arg: str | None, path: str = CAMERA_FILE) -> int:
    """Explicit CLI argument wins; otherwise the saved pick; else 0."""
    if arg is not None:
        return int(arg)
    return load_camera_index(path)


def open_camera(index: int, warmup_seconds: float = 10.0):
    """Open camera `index`, request 1080p, wait for a real frame.

    Returns the cv2.VideoCapture. Raises RuntimeError with a checklist
    if no frame arrives -- the usual causes are macOS camera
    permission, another app (FaceTime/Photo Booth) holding the camera,
    or the iPhone not being locked, landscape, and stationary.
    """
    import cv2

    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    deadline = time.time() + warmup_seconds
    while time.time() < deadline:
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size:
                return cap
        time.sleep(0.2)
    cap.release()
    raise RuntimeError(
        f"camera {index} opened but delivered no frames in "
        f"{warmup_seconds:.0f}s. Check: (1) System Settings -> Privacy "
        "& Security -> Camera allows Terminal/VS Code; (2) FaceTime / "
        "Photo Booth are quit (they hold the camera); (3) for "
        "Continuity Camera the iPhone is locked, landscape, stationary, "
        "on the same Apple Account, Wi-Fi + Bluetooth on -- or plug in "
        "USB; (4) run scripts/find_camera.py to see which index is "
        "which camera."
    )


def describe(cap) -> str:
    import cv2

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    return f"{w}x{h}" + (f" @ {fps:.0f}fps" if fps and fps > 0 else "")
