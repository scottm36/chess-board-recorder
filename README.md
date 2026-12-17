# Chess Board Recorder — phase 1 starter

Watches a real wooden board with an overhead camera, records the moves
of an over-the-board game, and produces a PGN you can analyze.

**Key idea: move inference, not piece recognition.** The program knows
the position and whose turn it is, so the camera only has to answer
"which squares changed?" A normal move changes 2 squares, castling 4,
en passant 3 — and usually exactly one legal move fits. That sidesteps
the hard problem (classifying light wood pieces on light wood squares).

## What's here (phase 1 + 2 core, tested)

- `chess_recorder/board.py` — perspective warp from 4 clicked corners,
  slice into 64 squares, per-square change scores. Numpy only; OpenCV
  is used just for the warp.
- `chess_recorder/infer.py` — changed squares + legal moves → the move.
  Handles captures, castling, en passant; promotion returns all piece
  choices for the UI to ask about.
- `chess_recorder/recorder.py` — `GameRecorder`: feed settled warped
  board images, get SAN moves and a running PGN. Flags `no_match` /
  `ambiguous` instead of guessing.
- `scripts/find_camera.py` — previews each camera index, saves the
  one showing your board to `camera.json` (no guessing index 1 vs 2).
- `scripts/calibrate.py` — click a1/h1/h8/a8 corners once, saves
  `corners.json`. `u` undoes a click, `p` saves `snapshot.jpg`.
  Camera must not move after this.
- `scripts/record.py` — webcam loop with settle detection (waits for
  hands to leave the frame), prints moves, prints PGN on quit.
- `tests/test_recorder.py` — inference + end-to-end tests on a
  synthetic board. All passing.

## Run it (Mac / VS Code)

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_recorder.py
python scripts/find_camera.py      # pick the overhead camera, saved
python scripts/calibrate.py        # click the 4 corners
python scripts/record.py           # set up pieces, press r, play
```

Camera choices: a USB webcam on an arm/tripod, or your iPhone as a
Continuity Camera (macOS sees it as a webcam; `find_camera.py` finds
its index for you). For Continuity: same Apple Account, Wi-Fi +
Bluetooth on, iPhone locked in landscape and stationary overhead,
FaceTime/Photo Booth quit (they hold the camera), and Center Stage /
Portrait / Desk View off in the Mac menu-bar video controls — Center
Stage pans and zooms, which breaks calibration. Wireless is fine for
calibrating; USB is steadier for a full game and keeps the phone
charged. Fixed position and diffuse overhead light matter more than
resolution. Keep captured pieces, clocks, and coffee out of the
board frame.

## Tuning on your actual board

The one number to tune is `threshold` (default 12.0, mean brightness
change per square). Play a few test moves, look at the printed changed
squares, and if light-piece-on-light-square moves are missed (or
shadows trigger false squares), adjust. A photo of your board from
camera height is the fastest way to sanity-check corner detection and
thresholds before a real game.

## Dataset capture (toward learned occupancy)

The missed-move cases so far are occupancy problems (dark piece on a
dark square, light on light), not piece-identity problems. To train a
small empty/white/black square classifier on this board, run:

```
python scripts/record.py --capture
```

At the baseline and after every accepted or manual move it saves the
full warped board plus 64 labeled square crops under
`dataset/<session>/plyNNN/`, appending one row per crop to
`dataset/labels.jsonl` (square, square color, label, piece, FEN,
source). `dataset/` is gitignored. A few games = thousands of crops;
then occupancy scoring can be A/B-tested against the brightness
differ without changing the move-inference architecture.

## Next phases

3. **UI** — live 2D position mirror + move list (Streamlit works, but
   the camera loop runs locally, so this lives on your Mac, not
   Community Cloud). Tap-to-confirm for promotions and no-match flags.
4. **Analysis** — Stockfish (free, local) for post-game review: eval
   graph, blunder detection. Plus one-tap upload of the PGN to
   **Lichess** (free, real API, import gives a shareable analysis board
   + opening explorer). Chess.com's API is read-only for finished
   games, so Lichess is the right home for this.

Note: engine analysis is for after the game / casual OTB review —
using it during a rated online game would be cheating. Recording your
real-life games and reviewing them after is exactly what this is for.
