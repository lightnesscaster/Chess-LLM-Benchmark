"""
Leela Chess Zero network with no search.

Runs a Leela network through lc0's Python bindings (`lczero.backends`) and plays
from a single network evaluation, without lc0's tree search:

- policy: the legal move with the highest policy-head output. This is the move
  lc0 itself plays at `go nodes 1` with a fresh tree.
- value: every legal move is played and the resulting position is scored by the
  value head alone (one ply, no search); the best one is played.

Requires the lc0 Python bindings (scripts/install_leela.sh) and a Leela weights
file (.pb.gz).
"""

import random
from pathlib import Path
from typing import Optional

import chess
import chess.polyglot

from .base_engine import BaseEngine

MATE_SCORE = 10.0  # Above any value-head Q, which lies in [-1, 1]
MODES = ("policy", "value")

# One loaded network per (weights, backend, options), shared by every Leela engine
# in the process: a large network takes a lot of memory and time to load.
_BACKENDS: dict = {}


def _load_backend(weights_path: str, backend: Optional[str], backend_options: Optional[str]):
    """Load the network once per process and return the lczero Backend."""
    key = (str(Path(weights_path).resolve()), backend, backend_options)
    if key not in _BACKENDS:
        try:
            from lczero.backends import Backend, Weights
        except ImportError as error:
            raise RuntimeError(
                "Leela engines need lc0's Python bindings (lczero.backends); "
                "install them with scripts/install_leela.sh"
            ) from error
        if not Path(weights_path).exists():
            raise FileNotFoundError(
                f"Leela weights not found at {weights_path}; fetch them with scripts/install_leela.sh"
            )
        weights = Weights(str(weights_path))
        _BACKENDS[key] = Backend(weights=weights, backend=backend, options=backend_options)
    return _BACKENDS[key]


class LeelaEngine(BaseEngine):
    """
    No-search Leela Chess Zero player.

    Modes:
    - policy: plays the legal move with the highest policy-head output. Deterministic.
    - value: plays the legal move whose resulting position the value head scores
      best for the mover (Q = win - loss probability). Checkmate after the move is
      best; stalemate, insufficient material and claimable 3-fold or 50-move draws
      after the move score 0, as for the no-search NNUE player. Deterministic.

    The network sees the game's real move history (Leela's input includes the last
    8 positions). Engine anchors here are deterministic too, so the first
    `book_plies` plies come from a polyglot book (uniformly random) to give each
    game a different opening.
    """

    def __init__(
        self,
        player_id: str,
        rating: int,
        weights_path: str,
        mode: str = "policy",
        backend: Optional[str] = None,
        backend_options: Optional[str] = None,
        opening_book_path: Optional[str] = None,
        book_plies: int = 10,
        seed: Optional[int] = None,
    ):
        """
        Initialize the Leela engine.

        Args:
            player_id: Unique identifier
            rating: Starting rating (updated like an LLM's when anchor: false)
            weights_path: Path to the Leela network (.pb.gz)
            mode: "policy" (policy head's top move) or "value" (value head, one ply)
            backend: lc0 backend name (e.g. "blas", "eigen", "metal", "cuda");
                None lets lc0 pick its default
            backend_options: lc0 backend options string, if any
            opening_book_path: Polyglot .bin book for the first plies
            book_plies: Use the book while the game is shorter than this many plies
            seed: Random seed for book choices
        """
        if mode not in MODES:
            raise ValueError(f"Leela mode must be one of {MODES}, got '{mode}'")
        super().__init__(player_id, rating)
        self.weights_path = weights_path
        self.mode = mode
        self.backend = backend
        self.backend_options = backend_options
        self.opening_book_path = opening_book_path
        self.book_plies = book_plies
        self._rng = random.Random(seed)
        self._book: Optional[chess.polyglot.MemoryMappedReader] = None
        if opening_book_path and Path(opening_book_path).exists():
            self._book = chess.polyglot.open_reader(opening_book_path)
        self._backend = None

    def _ensure_backend(self):
        if self._backend is None:
            self._backend = _load_backend(self.weights_path, self.backend, self.backend_options)
        return self._backend

    @staticmethod
    def _game_state(board: chess.Board, extra_moves: tuple[str, ...] = ()):
        """The position with its move history, as lc0 sees it after `position ... moves`."""
        from lczero.backends import GameState

        root = board.root()
        moves = [move.uci() for move in board.move_stack] + list(extra_moves)
        if root.fen() == chess.STARTING_FEN:
            return GameState(moves=moves)
        return GameState(fen=root.fen(), moves=moves)

    def policy_logits(self, board: chess.Board) -> dict[str, float]:
        """Raw policy-head output for every legal move (UCI keys)."""
        backend = self._ensure_backend()
        state = self._game_state(board)
        (output,) = backend.evaluate(state.as_input(backend))
        moves = state.moves()
        logits = output.p_raw(*state.policy_indices())
        return dict(zip(moves, logits))

    def child_values(self, board: chess.Board, moves: list[chess.Move]) -> dict[str, float]:
        """Value-head Q of the position after each move, from the mover's side."""
        if not moves:
            return {}
        backend = self._ensure_backend()
        inputs = [self._game_state(board, (move.uci(),)).as_input(backend) for move in moves]
        outputs = backend.evaluate(*inputs)
        # Q is from the side to move after the move, i.e. the opponent's.
        return {move.uci(): -output.q() for move, output in zip(moves, outputs)}

    def _book_move(self, board: chess.Board) -> Optional[chess.Move]:
        """A uniformly random book move (weighted choice repeats main lines too often)."""
        if self._book is None or board.ply() >= self.book_plies:
            return None
        moves = sorted({entry.move for entry in self._book.find_all(board)}, key=chess.Move.uci)
        return self._rng.choice(moves) if moves else None

    def _policy_move(self, board: chess.Board) -> chess.Move:
        logits = self.policy_logits(board)
        legal = sorted(board.legal_moves, key=chess.Move.uci)
        missing = [move.uci() for move in legal if move.uci() not in logits]
        if missing:
            raise RuntimeError(f"lc0 and python-chess disagree on legal moves {missing} in {board.fen()}")
        return max(legal, key=lambda move: logits[move.uci()])

    def _value_move(self, board: chess.Board) -> chess.Move:
        scores: dict[str, float] = {}
        to_evaluate = []
        for move in board.legal_moves:
            board.push(move)
            if board.is_checkmate():
                scores[move.uci()] = MATE_SCORE
            elif (board.is_stalemate() or board.is_insufficient_material()
                  or board.can_claim_threefold_repetition() or board.can_claim_fifty_moves()):
                scores[move.uci()] = 0.0
            else:
                to_evaluate.append(move)
            board.pop()
        scores.update(self.child_values(board, to_evaluate))
        legal = sorted(board.legal_moves, key=chess.Move.uci)
        return max(legal, key=lambda move: scores[move.uci()])

    def select_move(self, board: chess.Board) -> chess.Move:
        """Select a move: book first, then the configured mode."""
        move = self._book_move(board)
        if move is not None:
            return move
        if board.legal_moves.count() == 1:
            return next(iter(board.legal_moves))
        if self.mode == "policy":
            return self._policy_move(board)
        return self._value_move(board)

    def close(self) -> None:
        """Close the book. The loaded network stays cached for the process."""
        self._backend = None
        if self._book is not None:
            self._book.close()
            self._book = None
