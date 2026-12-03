from pathlib import Path

import chess
import yaml

from cli import create_engines
from engines.nnue_engine import NNUEEngine


ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_registers_both_nnue_players_as_rated_engines():
    config = yaml.safe_load((ROOT / "config/benchmark.yaml").read_text())
    engines, anchors, ghosts = create_engines(config)
    for player_id, mode in (("stockfish-nnue-pure", "pure"), ("stockfish-nnue-depth1", "depth1")):
        engine = engines[player_id]
        assert isinstance(engine, NNUEEngine)
        assert engine.mode == mode
        assert player_id not in anchors and player_id not in ghosts
        engine.close()


def test_pure_mode_prefers_mate_and_scores_stalemate_as_zero(monkeypatch):
    engine = NNUEEngine("nnue", 400, "unused")
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")  # Ra8 is mate
    monkeypatch.setattr(engine, "move_evals", lambda b: {m.uci(): 500 for m in b.legal_moves})
    assert engine.select_move(board) == chess.Move.from_uci("a1a8")

    board = chess.Board("7k/8/8/8/8/8/8/K6Q w - - 0 1")  # Qg6 stalemates
    monkeypatch.setattr(engine, "move_evals", lambda b: {m.uci(): -100 for m in b.legal_moves})
    move = engine.select_move(board)
    board.push(move)
    assert board.is_stalemate()


def test_book_supplies_only_the_first_plies():
    engine = NNUEEngine("nnue", 400, "unused", opening_book_path=str(ROOT / "data/openings/gm2001.bin"),
                        book_plies=2, seed=1)
    board = chess.Board()
    assert engine._book_move(board) in board.legal_moves
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert engine._book_move(board) is None
    engine.close()
