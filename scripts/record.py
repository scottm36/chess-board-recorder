"""Live recording loop: webcam -> warped board -> inferred moves -> PGN.

Usage:  python scripts/record.py [camera_index] [--capture]
With no index it uses the pick saved by scripts/find_camera.py.
--capture saves labeled square crops (dataset/, gitignored) at the
baseline and after every accepted/manual move, for training a future
occupancy classifier on this board/pieces/lighting.
Needs corners.json from scripts/calibrate.py, camera fixed overhead.

Settle detection: a frame only counts when it is nearly identical to
the previous frame (no hands moving) for SETTLE_FRAMES in a row.
Keys: q quit (prints PGN), m enter a missed move manually in the
terminal (SAN like Nc6 or UCI like b8c6), r start a NEW game from the current
board image (resets move history and baseline -- press it only with
the starting position set up). Nothing is observed before the first
r, so setting up pieces never produces spurious no_match spam.
"""
import datetime
import json
import pathlib
import sys

import chess
import cv2
import numpy as np

sys.path.insert(0, ".")
from chess_recorder import GameRecorder, draw_grid, render_panel, warp_board
from chess_recorder.camera import describe, open_camera, resolve_camera_index
from chess_recorder.dataset import DatasetCapture

SETTLE_FRAMES = 10      # ~0.33s at 30fps
SETTLE_EPSILON = 2.0    # mean abs diff vs previous frame
REOBSERVE_EVERY = 6     # frames between re-checks while stable


def should_observe(stable: int) -> bool:
    """Observe when the board first settles, then periodically.

    A slow or low-contrast move (light pawn a2-a3) may never break
    the settle epsilon, so the stable counter sails past the one
    observation point and the move is never looked at. Periodic
    re-observation while stable catches those; observe() is cheap
    and returns no_change when nothing moved.
    """
    return stable >= SETTLE_FRAMES and (stable - SETTLE_FRAMES) % REOBSERVE_EVERY == 0


def autosave(recorder) -> None:
    """Write the PGN after every move so a crash loses nothing."""
    games = pathlib.Path("games")
    games.mkdir(exist_ok=True)
    (games / "autosave.pgn").write_text(recorder.pgn() + "\n")


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--capture"]
    capture = DatasetCapture() if "--capture" in sys.argv else None
    camera = resolve_camera_index(args[0] if args else None)
    with open("corners.json") as f:
        corners = json.load(f)
    try:
        cap = open_camera(camera)
    except RuntimeError as e:
        raise SystemExit(str(e))
    print(f"camera {camera}: {describe(cap)}")

    recorder = None  # created by pressing r with the start position set
    status = "set up the start position, press r"
    prev_gray = None
    stable = 0
    last_reported = None  # (status, frozenset(changed)) to avoid spam
    panel_cache = {}      # (fen, status) -> rendered panel
    click_state = {"square": None, "fix": False, "warped": None,
                   "status": None}
    typing = {"active": False, "text": ""}  # in-window manual entry

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or recorder is None:
            return
        square = square_at(x, y)
        if square is None:
            return
        if click_state["square"] is None:
            click_state["square"] = square
            click_state["status"] = f"selected {square}; click destination"
            return
        src, click_state["square"] = click_state["square"], None
        warped_now = click_state["warped"]
        try:
            if click_state["fix"]:
                desc = recorder.fix_move(src, square, warped_now)
                click_state["status"] = f"fixed: {desc}"
                print(f"fix mode: {desc}")
            else:
                move = chess.Move.from_uci(src + square)
                # Promotion: default to queen on click entry.
                if move not in recorder.board.legal_moves:
                    move = chess.Move.from_uci(src + square + "q")
                san = recorder.apply(move, warped_now)
                click_state["status"] = f"manual: {san}"
                print(f"click move applied: {san}")
                if capture is not None:
                    capture.capture(warped_now, recorder.board,
                                    source="manual")
        except ValueError as e:
            click_state["status"] = f"could not apply {src}->{square}: {e}"
            print(click_state["status"])

    def square_at(x, y):
        # Warped board occupies x 0..800; panel board starts after it
        # plus the 30px coordinate border, 65px squares.
        if 0 <= x < 800 and 0 <= y < 800:
            col, row = x // 100, y // 100
        elif 830 <= x < 830 + 520 and 30 <= y < 30 + 520:
            col, row = (x - 830) // 65, (y - 30) // 65
        else:
            return None
        return f"{'abcdefgh'[col]}{8 - row}"

    cv2.namedWindow("board (warped) + position")
    cv2.setMouseCallback("board (warped) + position", on_mouse)
    print("Set up the starting position, then press r to start. q quits.")
    if capture is not None:
        print(f"dataset capture on: {capture.root}/{capture.session}/")
    failures = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            # Continuity Camera hiccup (phone locked, focus hunt,
            # Wi-Fi drop): try to reopen instead of exiting and
            # losing the game. PGN is autosaved after every move,
            # so even a hard exit loses nothing.
            failures += 1
            if failures > 30:
                print("camera lost; exiting (PGN autosaved)")
                break
            print(f"camera frame failed ({failures}); reopening...")
            cap.release()
            import time
            time.sleep(1.0)
            try:
                cap = open_camera(camera)
                failures = 0
                print(f"camera back: {describe(cap)}")
                status = "camera reconnected"
                prev_gray = None
                stable = 0
            except RuntimeError:
                pass
            continue
        warped = warp_board(frame, corners)
        gray = warped.mean(axis=2)
        if prev_gray is not None and np.abs(gray - prev_gray).mean() < SETTLE_EPSILON:
            stable += 1
        else:
            stable = 0
        prev_gray = gray

        if recorder is not None and should_observe(stable):
            obs = recorder.observe(warped)
            if obs.status == "move":
                ply = len(recorder.board.move_stack)
                number = (ply + 1) // 2
                dots = "." if ply % 2 == 1 else "..."
                print(f"{number}{dots} {obs.san}  "
                      f"(changed: {sorted(obs.changed)})")
                status = f"{number}{dots} {obs.san}"
                last_reported = None
                if capture is not None:
                    capture.capture(warped, recorder.board, source="move")
                autosave(recorder)
            elif obs.status == "rebaselined":
                status = "re-baselined; enter missed move with m"
                print("persistent no_match: re-baselined to current "
                      "board. If a move was missed, press m and enter "
                      "it before playing the next move.")
                last_reported = None
            elif obs.status == "pending_castle":
                status = "castling? waiting for king/rook"
            elif obs.status in ("ambiguous", "no_match"):
                # A settle can trigger mid-move (hand paused, piece in
                # transit over a square). Don't get stuck: reset the
                # settle counter so we re-observe once the board is
                # stable again. Report each distinct result once, with
                # the top change scores for threshold tuning.
                report = (obs.status, frozenset(obs.changed))
                if report != last_reported:
                    top = sorted(obs.scores.items(),
                                 key=lambda kv: -kv[1])[:6]
                    print(f"[{obs.status}] changed={sorted(obs.changed)} "
                          f"candidates={[m.uci() for m in obs.candidates]} "
                          f"top scores={[(k, round(v, 1)) for k, v in top]} "
                          f"-- retrying when stable; fix the board or "
                          f"press r to re-baseline")
                    last_reported = report
                    status = f"{obs.status}: {sorted(obs.changed)}"
                # Quick retry: re-observe in a few frames instead of
                # a full re-settle (the old stable=0 added ~0.7s per
                # transient no_match, the main felt lag).
                stable = SETTLE_FRAMES - 3

        click_state["warped"] = warped
        if click_state["status"]:
            status = click_state["status"]
            click_state["status"] = None
            last_reported = None
        board = recorder.board if recorder is not None else chess.Board()
        cache_key = (board.fen(), status)
        if cache_key not in panel_cache:
            panel_cache.clear()
            panel_cache[cache_key] = render_panel(
                board, status, height=warped.shape[0])
        panel = panel_cache[cache_key]
        cv2.imshow("board (warped) + position", np.hstack([draw_grid(warped), panel]))
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if typing["active"]:
            # In-window notation entry. Terminal input() blocks the
            # OpenCV event loop and macOS shows the spinning wheel,
            # so typing happens here: m starts, Enter applies,
            # Esc cancels, Backspace deletes.
            if key in (13, 10):  # Enter
                text = typing["text"].strip()
                typing["active"] = False
                typing["text"] = ""
                if text and recorder is not None:
                    try:
                        move = recorder.parse_manual(text)
                        san = recorder.apply(move, warped)
                        status = f"manual: {san}"
                        last_reported = None
                        print(f"manual move applied: {san}")
                        if capture is not None:
                            capture.capture(warped, recorder.board,
                                            source="manual")
                    except ValueError as e:
                        status = f"could not apply {text!r}: {e}"
                        print(status)
            elif key == 27:  # Esc
                typing["active"] = False
                typing["text"] = ""
                status = "manual entry cancelled"
            elif key in (8, 127):  # Backspace
                typing["text"] = typing["text"][:-1]
                status = f"move: {typing['text']}"
            elif 32 <= key < 127:
                typing["text"] += chr(key)
                status = f"move: {typing['text']}"
            continue
        if key == ord("m") and recorder is not None:
            typing["active"] = True
            typing["text"] = ""
            status = "type move (Nc3 or b1c3), Enter applies, Esc cancels"
        if key == ord("u") and recorder is not None:
            obs = recorder.undo_and_recheck(warped)
            last_reported = None
            if obs.status == "move":
                status = f"rechecked: {obs.san}"
                print(f"undo + recheck found the real move: {obs.san}")
                autosave(recorder)
            elif obs.status == "no_change":
                status = "nothing to undo"
            else:
                status = "undid; recheck no match -- enter with m or click"
                print("undid last move; board does not match a legal "
                      "move yet -- enter it with m or click squares")
        if key == ord("x"):
            click_state["fix"] = not click_state["fix"]
            click_state["square"] = None
            status = ("FIX MODE: click piece, then destination"
                      if click_state["fix"] else "fix mode off")
            print(status)
        if key == ord("r"):
            recorder = GameRecorder()
            recorder.set_reference(warped)
            stable = 0
            last_reported = None
            status = "new game"
            print("new game; baseline set:", recorder.board.fen())
            if capture is not None:
                capture.capture(warped, recorder.board, source="baseline")
    cap.release()
    cv2.destroyAllWindows()
    if recorder is not None and recorder.board.move_stack:
        pgn = recorder.pgn()
        print("\n" + pgn)
        games = pathlib.Path("games")
        games.mkdir(exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        path = games / f"game-{stamp}.pgn"
        path.write_text(pgn + "\n")
        print(f"saved {path}")
    if capture is not None:
        print(f"dataset: {capture.positions} positions "
              f"({capture.positions * 64} labeled crops) in "
              f"{capture.root}/{capture.session}/")


if __name__ == "__main__":
    main()
