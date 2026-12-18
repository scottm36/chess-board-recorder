"""Run: python -m pytest tests/   (or plain: python tests/test_recorder.py)"""
import sys

sys.path.insert(0, ".")

import chess
import numpy as np

from chess_recorder import GameRecorder, infer_moves, infer_moves_tolerant, move_lines, render_panel, slice_squares
from chess_recorder.board import square_diff_scores
from chess_recorder.infer import infer_moves_ranked


def test_normal_move():
    board = chess.Board()
    assert [m.uci() for m in infer_moves(board, {"e2", "e4"})] == ["e2e4"]


def test_capture_is_two_squares():
    board = chess.Board()
    for uci in ["e2e4", "d7d5"]:
        board.push_uci(uci)
    assert [m.uci() for m in infer_moves(board, {"e4", "d5"})] == ["e4d5"]


def test_castling_is_four_squares():
    board = chess.Board(
        "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1"
    )
    moves = infer_moves(board, {"e1", "g1", "h1", "f1"})
    assert [m.uci() for m in moves] == ["e1g1"]


def test_en_passant_is_three_squares():
    board = chess.Board()
    for uci in ["e2e4", "a7a6", "e4e5", "d7d5"]:
        board.push_uci(uci)
    moves = infer_moves(board, {"e5", "d6", "d5"})
    assert [m.uci() for m in moves] == ["e5d6"]


def test_promotion_is_ambiguous():
    board = chess.Board("8/P7/8/8/8/8/k6K/8 w - - 0 1")
    moves = infer_moves(board, {"a7", "a8"})
    assert sorted(m.uci() for m in moves) == ["a7a8b", "a7a8n", "a7a8q", "a7a8r"]


def test_illegal_change_matches_nothing():
    board = chess.Board()
    assert infer_moves(board, {"e2", "e5"}) == []


def synthetic_board(pieces: dict[str, int]) -> np.ndarray:
    """800x800 gray board; `pieces` maps square -> brightness blob."""
    img = np.zeros((800, 800), dtype=np.uint8)
    for row in range(8):
        for col in range(8):
            img[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100] = (
                200 if (row + col) % 2 == 0 else 80
            )
    for square, value in pieces.items():
        col = ord(square[0]) - ord("a")
        row = 8 - int(square[1])
        img[row * 100 + 25:row * 100 + 75, col * 100 + 25:col * 100 + 75] = value
    return img


def test_recorder_end_to_end():
    rec = GameRecorder(threshold=12.0)
    rec.set_reference(synthetic_board({"e2": 255, "e7": 0}))
    obs = rec.observe(synthetic_board({"e4": 255, "e7": 0}))
    assert obs.status == "move" and obs.san == "e4"
    obs = rec.observe(synthetic_board({"e4": 255, "e5": 0}))
    assert obs.status == "move" and obs.san == "e5"
    assert "1. e4 e5" in rec.pgn()


def test_apply_rejects_illegal_move():
    rec = GameRecorder()
    img = synthetic_board({})
    try:
        rec.apply(chess.Move.from_uci("e2e5"), img)
    except ValueError:
        pass
    else:
        raise AssertionError("illegal move was accepted")
    assert rec.board.fen() == chess.STARTING_FEN  # state untouched


def test_square_diff_validates_inputs():
    squares = slice_squares(synthetic_board({}))
    broken = dict(squares)
    del broken["e4"]
    try:
        square_diff_scores(squares, broken)
    except ValueError:
        pass
    else:
        raise AssertionError("missing square was not flagged")
    misshapen = dict(squares)
    misshapen["e4"] = squares["e4"][:10, :10]
    try:
        square_diff_scores(squares, misshapen)
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch was not flagged")


def test_tolerant_inference_ignores_spurious_square():
    # Real-board case: 1. e4, then ...d5 read as {d7, d5, e4} because
    # the e4 pawn was nudged / shadowed. d7-d5 is the unique legal
    # move whose squares are all in the changed set.
    board = chess.Board()
    board.push_uci("e2e4")
    scores = {"d7": 82.8, "d5": 37.7, "e4": 30.4}
    moves = infer_moves_tolerant(board, {"d7", "d5", "e4"}, scores)
    assert [m.uci() for m in moves] == ["d7d5"]


def test_tolerant_inference_refuses_ambiguity():
    board = chess.Board()
    # e2e4 and d2d4 both fit inside this changed set with 2 extras.
    moves = infer_moves_tolerant(board, {"e2", "e4", "d2", "d4"}, {})
    assert moves == []


def test_panel_render_and_move_lines():
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "f1c4", "g8f6"):
        board.push_uci(uci)
    assert move_lines(board) == ["1. e4 e5", "2. Bc4 Nf6"]
    panel = render_panel(board, "2... Nf6", height=800)
    assert panel.shape == (800, 580, 3)
    assert panel.dtype.name == "uint8"


def test_analyze_classify_and_format():
    from chess_recorder.analyze import MoveReport, classify, format_report
    assert classify(0) == "best/good"
    assert classify(30) == "inaccuracy"
    assert classify(100) == "mistake"
    assert classify(300) == "blunder"
    text = format_report([
        MoveReport(1, "White", "e4", 20, 25, 0, "best/good", None),
        MoveReport(1, "Black", "d5", 25, 180, 155, "blunder", "e5"),
    ])
    assert "1. e4" in text and "1... d5" in text
    assert "(best: e5)" in text and "Black: avg loss 155cp" in text


def test_soft_threshold_recovers_dark_on_dark():
    # Real-board case: ...Nb8-c6, b8 scored 9.4 (dark knight leaving
    # a dark square), c6 scored 60.7, neighbours b7/g1 ~11-12.
    rec = GameRecorder()
    for uci in ("e2e4", "d7d5", "d2d3", "d5e4", "d3e4"):
        rec.board.push_uci(uci)
    # Build synthetic warped images: baseline, then paint c6 only,
    # with a faint change on b8.
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    img2 = img.copy()
    img2[200:300, 200:300] = 200   # c6 square (file 2, rank 6 -> row 2)
    img2[0:100, 100:200] = 28      # b8 faint: mean diff ~9-10 with blur-free slice
    obs = rec.observe(img2)
    assert obs.status == "move" and obs.san == "Nc6", obs


def test_should_observe_periodic():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "record", "scripts/record.py")
    record = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(record)
    assert not record.should_observe(record.SETTLE_FRAMES - 1)
    assert record.should_observe(record.SETTLE_FRAMES)
    assert not record.should_observe(record.SETTLE_FRAMES + 1)
    assert record.should_observe(record.SETTLE_FRAMES + record.REOBSERVE_EVERY)
    assert record.should_observe(record.SETTLE_FRAMES + 2 * record.REOBSERVE_EVERY)


def test_castling_two_step_not_read_as_rook_move():
    # Rook half of O-O lands first: hold, then king half completes it.
    rec = GameRecorder(fen="r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1")
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    rook_only = img.copy()
    rook_only[0:100, 500:600] = 200   # f8
    rook_only[0:100, 700:800] = 200   # h8
    obs = rec.observe(rook_only)
    assert obs.status == "pending_castle", obs
    full = rook_only.copy()
    full[0:100, 400:500] = 200        # e8
    full[0:100, 600:700] = 200        # g8
    obs = rec.observe(full)
    assert obs.status == "move" and obs.san == "O-O", obs


def test_rook_move_applies_after_castle_hold():
    rec = GameRecorder(fen="r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1")
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    rook_only = img.copy()
    rook_only[0:100, 500:600] = 200
    rook_only[0:100, 700:800] = 200
    statuses = [rec.observe(rook_only).status for _ in range(4)]
    assert statuses[:3] == ["pending_castle"] * 3
    assert statuses[3] == "move"
    assert rec.board.peek().uci() == "h8f8"


def test_ranked_inference_survives_shadow_file():
    # 1.e4 d6 2.d4 e5, White plays Nf3 while a shadow marks the
    # a-file changed. Tolerant inference rejects (>2 extras);
    # ranked fallback accepts because g1/f3 scored strongest.
    board = chess.Board()
    for uci in ("e2e4", "d7d6", "d2d4", "e7e5"):
        board.push_uci(uci)
    scores = {sq: 3.0 for sq in
              (chess.square_name(i) for i in range(64))}
    for sq in ("a2", "a3", "a4", "a5", "a6", "b1"):
        scores[sq] = 15.0
    scores["g1"] = 40.0
    scores["f3"] = 38.0
    changed = {sq for sq, v in scores.items() if v >= 12.0}
    assert infer_moves_tolerant(board, changed, scores) == []
    got = infer_moves_ranked(board, scores)
    assert [m.uci() for m in got] == ["g1f3"]


def test_ranked_inference_refuses_close_call():
    board = chess.Board()
    scores = {chess.square_name(i): 3.0 for i in range(64)}
    scores.update({"e2": 30.0, "e4": 30.0, "d2": 29.0, "d4": 29.0})
    assert infer_moves_ranked(board, scores) == []


def test_exposure_shift_is_not_a_move():
    # Whole board brightens by 40 (auto-exposure): no square should
    # score as changed. A real piece change on top still scores.
    img = np.full((800, 800, 3), 100, dtype=np.uint8)
    brighter = np.full((800, 800, 3), 140, dtype=np.uint8)
    from chess_recorder.board import changed_squares
    changed, scores = changed_squares(slice_squares(img), slice_squares(brighter))
    assert changed == set(), scores
    brighter[300:400, 400:500] = 20  # piece arrives on e5
    changed, scores = changed_squares(slice_squares(img), slice_squares(brighter))
    assert changed == {"e5"}, (changed, scores)


def test_ranked_refuses_contaminated_baseline():
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "d2d4", "e5d4"):
        board.push_uci(uci)
    scores = {chess.square_name(i): 3.0 for i in range(64)}
    scores.update({"g1": 50.0, "f3": 45.0, "f1": 40.0, "h1": 42.0,
                   "e2": 38.0, "g2": 36.0})
    changed = {sq for sq, v in scores.items() if v >= 12.0}
    assert infer_moves_ranked(board, scores, 12.0, changed) == []


def test_undo_takes_back_misread():
    rec = GameRecorder()
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    rec.apply(chess.Move.from_uci("e2e4"), img)
    rec.apply(chess.Move.from_uci("e7e5"), img)
    rec.undo(img)
    assert rec.board.peek().uci() == "e2e4"
    assert "e5" not in rec.pgn()


def test_autocalibrate_corners_from_inner():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "autocalibrate", "scripts/autocalibrate.py")
    auto = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auto)
    # Synthetic board: inner corners at frame (200..800, 150..750)
    inner = np.array([[200 + 100 * c, 150 + 100 * r]
                      for r in range(7) for c in range(7)], dtype=float)
    pts = auto.corners_from_inner(inner)
    # a1 bottom-left (100,850), h1 (900,850), h8 (900,50), a8 (100,50)
    expected = [[100, 850], [900, 850], [900, 50], [100, 50]]
    assert np.allclose(pts, expected, atol=1.0), pts


def test_persistent_no_match_rebaselines():
    rec = GameRecorder()
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    moved = img.copy()
    moved[0:100, 0:100] = 200  # a8 changed, no legal White move fits
    statuses = [rec.observe(moved).status for _ in range(10)]
    assert statuses[:9] == ["no_match"] * 9
    assert statuses[9] == "rebaselined"
    assert rec.observe(moved).status == "no_change"


def test_fix_move_corrects_position():
    rec = GameRecorder()
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    rec.apply(chess.Move.from_uci("e2e4"), img)
    desc = rec.fix_move("f8", "d6", img)
    assert desc == "b f8->d6"
    assert rec.board.piece_at(chess.parse_square("d6")).symbol() == "b"
    assert rec.board.piece_at(chess.parse_square("f8")) is None
    assert rec.board.turn == chess.WHITE


def test_parse_manual_forgiving():
    rec = GameRecorder()
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    assert rec.parse_manual("nc3").uci() == "b1c3"
    assert rec.parse_manual("Nc3").uci() == "b1c3"
    assert rec.parse_manual("b1c3").uci() == "b1c3"
    assert rec.parse_manual("e4").uci() == "e2e4"


def test_undo_and_recheck_finds_real_move():
    # Recorded e4 (wrong), board actually shows d4 played.
    rec = GameRecorder()
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    rec.set_reference(img)
    wrong = img.copy()
    wrong[600:700, 400:500] = 200  # e2
    wrong[400:500, 400:500] = 200  # e4
    rec.apply(chess.Move.from_uci("e2e4"), wrong)
    actual = img.copy()
    actual[600:700, 300:400] = 200  # d2
    actual[400:500, 300:400] = 200  # d4
    obs = rec.undo_and_recheck(actual)
    assert obs.status == "move" and obs.san == "d4", obs


def test_slice_orientation():
    squares = slice_squares(synthetic_board({"a1": 255}))
    assert squares["a1"].mean() > squares["h8"].mean()


def test_camera_index_roundtrip():
    import os, tempfile
    from chess_recorder.camera import (load_camera_index,
                                       resolve_camera_index,
                                       save_camera_index)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "camera.json")
        assert load_camera_index(path) == 0            # missing -> default
        save_camera_index(2, path)
        assert load_camera_index(path) == 2
        assert resolve_camera_index(None, path) == 2   # saved pick
        assert resolve_camera_index("1", path) == 1    # CLI arg wins


def test_dataset_capture_labels_and_dedupes():
    import json, tempfile
    from chess_recorder.dataset import DatasetCapture, square_color
    assert square_color("a1") == "dark" and square_color("h1") == "light"
    board = chess.Board()
    board.push_uci("e2e4")
    img = np.zeros((800, 800, 3), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
        cap = DatasetCapture(root=d, session="test")
        pos = cap.capture(img, board, source="move")
        assert pos is not None and (pos / "board.png").exists()
        assert len(list(pos.glob("*.png"))) == 65  # board + 64 crops
        rows = [json.loads(line) for line in
                open(f"{d}/labels.jsonl")]
        assert len(rows) == 64
        by_square = {r["square"]: r for r in rows}
        assert by_square["e4"]["label"] == "white"
        assert by_square["e4"]["piece"] == "P"
        assert by_square["e2"]["label"] == "empty"
        assert by_square["e7"]["label"] == "black"
        assert by_square["a1"]["piece"] == "R"
        assert by_square["a1"]["square_color"] == "dark"
        # Same position again (periodic re-observe) is a no-op.
        assert cap.capture(img, board) is None
        assert cap.positions == 1


if __name__ == "__main__":
    for name, fn in sorted(list(globals().items())):
        if name.startswith("test_"):
            fn()
            print(f"ok {name}")
    print("all tests passed")
