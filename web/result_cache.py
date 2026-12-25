"""Share completed Firestore games between the game library and the public Elo fit."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from game.models import GameResult

if TYPE_CHECKING:
    from google.cloud.firestore_v1 import CollectionReference

logger = logging.getLogger(__name__)

# Skip per-move debug data and timing arrays. Cost estimates need the move counts.
_FIELDS = sorted(set(GameResult.model_fields) - {"illegal_move_details", "timing_white", "timing_black"})
_FIELDS.extend(["timing_white.move_count", "timing_black.move_count"])


@dataclass(frozen=True)
class ResultSnapshot:
    revision: int
    games: tuple[GameResult, ...]


class ResultCache:
    """Poll only on requests. Each worker publishes complete snapshots to its readers."""

    POLL_SECONDS = 15
    FULL_REFRESH_SECONDS = 86400

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot: ResultSnapshot | None = None
        self._ids: set[str] = set()
        self._next_check = 0.0
        self._loaded_at = 0.0

    def read(self, invalidated: Callable[[float], bool]) -> ResultSnapshot | None:
        # Coalesce the initial load. Subsequent readers can use the last good snapshot.
        if not self._lock.acquire(blocking=self._snapshot is None):
            return self._snapshot
        try:
            now = time.time()
            force = invalidated(self._loaded_at)
            if now < self._next_check and not force:
                return self._snapshot
            from firebase_client import RESULTS_COLLECTION, get_firestore_client

            try:
                collection = get_firestore_client().collection(RESULTS_COLLECTION)
                self._refresh(collection, now, force or now - self._loaded_at >= self.FULL_REFRESH_SECONDS)
            except Exception:
                logger.exception("Could not refresh completed games from Firestore")
            self._next_check = time.time() + self.POLL_SECONDS
        finally:
            self._lock.release()
        return self._snapshot

    def _refresh(self, collection: CollectionReference, now: float, force: bool) -> None:
        previous = self._snapshot
        query = collection.select(_FIELDS)
        if previous is not None and not force:
            count = collection.count().get(timeout=5, retry=None)[0][0].value
            added = count - len(self._ids)
            if not added:
                return
            if added > 0:
                # Scheduled games are appended in completion order. If any row
                # overlaps, a delayed save or edit requires a full reconciliation.
                latest = query.order_by("created_at", direction="DESCENDING").limit(added)
                docs = list(latest.stream(timeout=10, retry=None))
                if len(docs) == added and not any(doc.id in self._ids for doc in docs):
                    try:
                        new_games = tuple(GameResult.from_json(doc.to_dict()) for doc in docs)
                    except (KeyError, ValueError, TypeError):
                        pass  # Reconcile below, including the IDs of any invalid records.
                    else:
                        self._ids.update(doc.id for doc in docs)
                        self._snapshot = ResultSnapshot(previous.revision + 1, previous.games + new_games)
                        return

        ids = set()
        games = []
        for doc in query.stream(timeout=60):
            ids.add(doc.id)
            try:
                games.append(GameResult.from_json(doc.to_dict()))
            except (KeyError, ValueError, TypeError):
                logger.warning("Skipping invalid game %s", doc.id)
        self._ids = ids
        self._snapshot = ResultSnapshot(previous.revision + 1 if previous else 1, tuple(games))
        self._loaded_at = now
