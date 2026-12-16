"""Find which camera index is your overhead iPhone / webcam, save it.

Usage:  python scripts/find_camera.py [max_index]

Probes indices 0..max_index (default 4) one at a time and shows each
preview. Press y (or Enter) on the view that shows your board from
above -- that index is saved to camera.json and calibrate.py /
record.py will use it automatically. n skips to the next camera,
q quits without saving.

Tip: mount the iPhone overhead in landscape and lock it first, and
quit FaceTime/Photo Booth -- they hold the camera while open.
"""
import sys

import cv2

sys.path.insert(0, ".")
from chess_recorder.camera import describe, open_camera, save_camera_index


def main() -> None:
    max_index = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for index in range(max_index + 1):
        print(f"trying camera {index} ...")
        try:
            cap = open_camera(index, warmup_seconds=4.0)
        except RuntimeError:
            print(f"  camera {index}: no frames, skipping")
            continue
        print(f"  camera {index}: {describe(cap)} -- y = this is the board, "
              "n = next, q = quit")
        choice = None
        while choice is None:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.putText(
                frame, f"camera {index}  y=board  n=next  q=quit",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2,
            )
            cv2.imshow("find camera", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("y"), 13, 10):
                choice = "y"
            elif key == ord("n"):
                choice = "n"
            elif key == ord("q"):
                choice = "q"
        cap.release()
        cv2.destroyAllWindows()
        if choice == "y":
            save_camera_index(index)
            print(f"saved camera {index} to camera.json -- now run "
                  "python scripts/calibrate.py")
            return
        if choice == "q":
            print("quit without saving")
            return
    print(
        "No camera chosen. For Continuity Camera check: iPhone XR or "
        "later, iOS 16+, Mac macOS Ventura+, same Apple Account, "
        "Wi-Fi + Bluetooth on, Settings -> General -> AirPlay & "
        "Continuity -> Continuity Camera on, phone locked + landscape "
        "+ stationary, FaceTime/Photo Booth quit. USB cable is the "
        "most reliable connection for a full game."
    )


if __name__ == "__main__":
    main()
