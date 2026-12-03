import sys
from pathlib import Path

import chess
import pytest
import yaml

from cli import create_engines
from engines import leela_engine
from engines.leela_engine import LeelaEngine


ROOT = Path(__file__).resolve().parents[1]
NET = ROOT / "data/engines_cache/leela/791556.pb.gz"


def test_benchmark_registers_both_leela_players_as_rated_engines():
    config = yaml.safe_load((ROOT / "config/benchmark.yaml").read_text())
    engines, anchors, ghosts = create_engines(config)
    for player_id, mode in (("leela-791556-policy", "policy"), ("leela-791556-value", "value")):
        engine = engines[player_id]
        assert isinstance(engine, LeelaEngine)
        assert engine.mode == mode
        assert player_id not in anchors and player_id not in ghosts
        engine.close()


def test_policy_mode_plays_the_highest_legal_logit(monkeypatch):
    engine = LeelaEngine("leela", 400, "unused", mode="policy")
    board = chess.Board()
    logits = {move.uci(): 0.0 for move in board.legal_moves}
    logits["g1f3"] = 3.0
    monkeypatch.setattr(engine, "policy_logits", lambda b: logits)
    assert engine.select_move(board) == chess.Move.from_uci("g1f3")


def test_value_mode_prefers_mate_and_scores_stalemate_as_zero(monkeypatch):
    engine = LeelaEngine("leela", 400, "unused", mode="value")
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8 is mate
    monkeypatch.setattr(engine, "child_values", lambda b, moves: {m.uci(): 0.9 for m in moves})
    assert engine.select_move(board) == chess.Move.from_uci("a1a8")

    board = chess.Board("7k/8/8/8/8/8/8/K6Q w - - 0 1")  # Qg6 stalemates
    monkeypatch.setattr(engine, "child_values", lambda b, moves: {m.uci(): -0.5 for m in moves})
    move = engine.select_move(board)
    board.push(move)
    assert board.is_stalemate()


def test_book_supplies_only_the_first_plies():
    engine = LeelaEngine("leela", 400, "unused", opening_book_path=str(ROOT / "data/openings/gm2001.bin"),
                         book_plies=2, seed=1)
    board = chess.Board()
    assert engine._book_move(board) in board.legal_moves
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert engine._book_move(board) is None
    engine.close()


def test_missing_bindings_explain_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "lczero.backends", None)
    monkeypatch.setattr(leela_engine, "_BACKENDS", {})
    engine = LeelaEngine("leela", 400, str(NET), mode="policy")
    with pytest.raises(RuntimeError, match="install_leela.sh"):
        engine.select_move(chess.Board())


@pytest.mark.skipif(not NET.exists(), reason="run scripts/install_leela.sh first")
def test_real_network_plays_legal_moves_and_sees_history():
    pytest.importorskip("lczero.backends")
    policy = LeelaEngine("leela-policy", 400, str(NET), mode="policy")
    value = LeelaEngine("leela-value", 400, str(NET), mode="value")
    board = chess.Board()
    for _ in range(12):
        engine = policy if board.turn == chess.WHITE else value
        board.push(engine.select_move(board))
    assert board.is_valid()
    values = value.child_values(board, list(board.legal_moves))
    assert values and all(-1.0 <= q <= 1.0 for q in values.values())

    # Same final position, reached by another move order: Leela's input includes
    # history, so the evaluation differs while the legal moves are the same.
    a, b = chess.Board(), chess.Board()
    for uci in ("g1f3", "g8f6", "d2d4", "d7d5"):
        a.push_uci(uci)
    for uci in ("d2d4", "d7d5", "g1f3", "g8f6"):
        b.push_uci(uci)
    assert a.board_fen() == b.board_fen()
    logits_a, logits_b = policy.policy_logits(a), policy.policy_logits(b)
    assert logits_a.keys() == logits_b.keys()
    assert logits_a != logits_b
