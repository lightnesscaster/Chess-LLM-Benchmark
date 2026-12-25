"""Scheduled games must reach both warm pages without a cache-reset POST."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import firebase_client
import web.app as web
from game.models import GameResult
from rating.rating_store import RatingStore
from web.result_cache import ResultCache


def game(index: int, winner: str = "white") -> SimpleNamespace:
    data = GameResult(
        game_id=str(index), white_id="model-a", black_id="model-b",
        winner=winner, termination="checkmate", moves=3,
        illegal_moves_white=0, illegal_moves_black=0,
        total_moves_white=2, total_moves_black=1, pgn_path="",
        created_at=f"2026-12-24T10:00:{index:02d}+00:00",
    ).to_json()
    return SimpleNamespace(id=str(index), to_dict=lambda: data)


@pytest.fixture
def history(monkeypatch):
    docs = [game(1)]
    collection = Mock()
    collection.count.return_value.get.side_effect = lambda **_: [[SimpleNamespace(value=len(docs))]]
    query = collection.select.return_value
    query.stream.side_effect = lambda **_: iter(docs)
    query.order_by.return_value.limit.side_effect = lambda n: SimpleNamespace(
        stream=lambda **_: iter(sorted(docs, key=lambda d: d.id, reverse=True)[:n])
    )
    client = SimpleNamespace(collection=lambda name: collection)
    monkeypatch.setattr(firebase_client, "get_firestore_client", lambda: client)
    return docs, collection


@pytest.mark.parametrize("first", ["games", "leaderboard"])
def test_both_pages_pick_up_new_results_on_either_request(monkeypatch, history, first):
    docs, collection = history
    cache = ResultCache()
    monkeypatch.setattr(web, "_result_cache", cache)
    monkeypatch.setattr(web, "_should_invalidate_cache", lambda _: False)
    monkeypatch.setattr(web, "metadata_changed_since", lambda _: False)
    monkeypatch.setattr(web, "applied_benchmark_generation", lambda: 0)
    monkeypatch.setattr(web, "get_anchors_from_config", lambda: {})
    monkeypatch.setattr(web, "get_all_engine_ids_from_config", lambda: set())
    monkeypatch.setattr(web, "RatingStore", lambda **_: RatingStore(snapshot=({}, {})))
    for key in ("_games_cache", "_leaderboard_cache"):
        monkeypatch.setattr(web, key, [])
    for key in ("_games_cache_time", "_leaderboard_cache_time", "_games_result_revision",
                "_leaderboard_result_revision", "_leaderboard_benchmark_generation"):
        monkeypatch.setattr(web, key, 0)
    monkeypatch.setattr(web, "_leaderboard_cache_min_games", None)

    def read():
        paths = ["games", "leaderboard"] if first == "games" else ["leaderboard", "games"]
        data = {key: client.get("/api/" + key).get_json() for key in paths}
        model = next(row for row in data["leaderboard"] if row["player_id"] == "model-a")
        return [g["game_id"] for g in data["games"]], model

    with web.app.test_client() as client:
        ids, before = read()
        assert ids == ["1"] and before["wins"] == 1
        docs.extend([game(2, "black"), game(3, "black")])
        assert read() == (ids, before)
        collection.count.assert_not_called()
        cache._next_check = 0
        ids, after = read()
        assert ids == ["3", "2", "1"]
        assert (after["games_played"], after["wins"], after["losses"]) == (3, 1, 2)
        assert after["rating"] < before["rating"]
        assert read() == (ids, after)
    collection.count.assert_called_once()
    query = collection.select.return_value
    query.stream.assert_called_once()
    query.order_by.return_value.limit.assert_called_once_with(2)


def test_backfill_removal_manual_refresh_and_outage(history):
    docs, collection = history
    cache = ResultCache()
    cache.POLL_SECONDS = 0

    def read(force=False):
        return cache.read(lambda _: force)

    first = read()
    assert read() is first
    docs.insert(0, game(0))
    assert {g.game_id for g in read().games} == {"0", "1"}
    docs.pop()
    current = read()
    assert [g.game_id for g in current.games] == ["0"]
    docs[0] = game(0, "black")
    assert read(force=True).games[0].winner == "black"
    previous = read()
    docs.append(game(2))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(collection.count.return_value, "get", Mock(side_effect=TimeoutError))
        assert read() is previous
    assert len(read().games) == 2
