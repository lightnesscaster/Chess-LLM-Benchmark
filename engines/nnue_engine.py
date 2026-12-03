"""
Stockfish NNUE engine with no search.

Plays the move whose resulting position Stockfish's static evaluation likes best,
without looking any further ahead. Requires a Stockfish 19 binary patched with the
`nnuemoves` UCI command (scripts/patch_stockfish_nnuemoves.py).
"""

import random
import subprocess
from pathlib import Path
from typing import Optional

import chess
import chess.engine
import chess.polyglot

from .base_engine import BaseEngine

MATE_SCORE = 10**6
MODES = ("pure", "depth1")


class NNUEEngine(BaseEngine):
    """
    No-search Stockfish NNUE player.

    Modes:
    - pure: one ply, no search, no quiescence. Every legal move is played and the
      resulting position gets Stockfish's static eval (the value search uses as its
      static eval) from the mover's side; the best one is played. Checkmate after
      the move is best; stalemate, insufficient material and claimable 3-fold or
      50-move draws after the move score 0. Deterministic.
    - depth1: Stockfish `go depth 1` (root moves plus quiescence search).

    Engine anchors here are deterministic too, so the first `book_plies` plies come
    from a polyglot book (uniformly random) to give each game a different opening.
    """

    def __init__(
        self,
        player_id: str,
        rating: int,
        stockfish_path: str,
        mode: str = "pure",
        opening_book_path: Optional[str] = None,
        book_plies: int = 10,
        seed: Optional[int] = None,
    ):
        """
        Initialize the NNUE engine.

        Args:
            player_id: Unique identifier
            rating: Starting rating (updated like an LLM's when anchor: false)
            stockfish_path: Path to the patched Stockfish 19 binary
            mode: "pure" (no search) or "depth1" (go depth 1)
            opening_book_path: Polyglot .bin book for the first plies
            book_plies: Use the book while the game is shorter than this many plies
            seed: Random seed for book choices
        """
        if mode not in MODES:
            raise ValueError(f"NNUE mode must be one of {MODES}, got '{mode}'")
        super().__init__(player_id, rating)
        self.stockfish_path = stockfish_path
        self.mode = mode
        self.opening_book_path = opening_book_path
        self.book_plies = book_plies
        self._rng = random.Random(seed)
        self._book: Optional[chess.polyglot.MemoryMappedReader] = None
        if opening_book_path and Path(opening_book_path).exists():
            self._book = chess.polyglot.open_reader(opening_book_path)
        self._process: Optional[subprocess.Popen] = None
        self._engine: Optional[chess.engine.SimpleEngine] = None

    def _send(self, line: str) -> None:
        self._process.stdin.write(line + "\n")
        self._process.stdin.flush()

    def _read_until(self, token: str) -> list[str]:
        lines = []
        while True:
            line = self._process.stdout.readline()
            if not line:
                raise RuntimeError(f"Stockfish exited unexpectedly ({self.stockfish_path})")
            line = line.strip()
            lines.append(line)
            if line.startswith(token):
                return lines

    def _ensure_process(self) -> None:
        """Lazily start the patched Stockfish and check it has `nnuemoves`."""
        if self._process is not None:
            return
        self._process = subprocess.Popen(
            [self.stockfish_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name Threads value 1")
        self._send("setoption name Hash value 1")
        self._send("isready")
        self._read_until("readyok")
        self._send("position startpos")
        self._send("nnuemoves")
        self._send("isready")
        if not any(line.startswith("nnuemove ") for line in self._read_until("readyok")):
            raise RuntimeError(
                f"{self.stockfish_path} has no 'nnuemoves' command; "
                "build it with scripts/patch_stockfish_nnuemoves.py"
            )

    def move_evals(self, board: chess.Board) -> dict[str, int]:
        """Static eval after each legal move, from the mover's side (internal units)."""
        self._ensure_process()
        self._send("position fen " + board.fen())
        self._send("nnuemoves")
        evals = {}
        for line in self._read_until("nnuemoves done"):
            if line.startswith("nnuemove "):
                _, move, _, final, _, _raw = line.split()
                evals[move] = int(final)
        return evals

    def _book_move(self, board: chess.Board) -> Optional[chess.Move]:
        """A uniformly random book move (weighted choice repeats main lines too often)."""
        if self._book is None or board.ply() >= self.book_plies:
            return None
        moves = sorted({entry.move for entry in self._book.find_all(board)}, key=chess.Move.uci)
        return self._rng.choice(moves) if moves else None

    def _pure_move(self, board: chess.Board) -> chess.Move:
        evals = self.move_evals(board)
        best_move, best_score = None, None
        for move in board.legal_moves:
            board.push(move)
            if board.is_checkmate():
                score = MATE_SCORE
            elif (board.is_stalemate() or board.is_insufficient_material()
                  or board.can_claim_threefold_repetition() or board.can_claim_fifty_moves()):
                score = 0
            else:
                score = evals[move.uci()]
            board.pop()
            if best_score is None or score > best_score:
                best_move, best_score = move, score
        return best_move

    def select_move(self, board: chess.Board) -> chess.Move:
        """Select a move: book first, then the configured mode."""
        move = self._book_move(board)
        if move is not None:
            return move
        if self.mode == "pure":
            return self._pure_move(board)
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
            self._engine.configure({"Threads": 1, "Hash": 16})
        return self._engine.play(board, chess.engine.Limit(depth=1)).move

    def close(self) -> None:
        """Close Stockfish and the book."""
        if self._process is not None:
            try:
                self._send("quit")
                self._process.wait(timeout=5)
            except Exception:
                self._process.kill()
            self._process = None
        if self._engine is not None:
            self._engine.quit()
            self._engine = None
        if self._book is not None:
            self._book.close()
            self._book = None
