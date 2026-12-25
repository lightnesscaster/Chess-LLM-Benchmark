"""
Flask web application for LLM Chess Benchmark.

Displays leaderboard and game library with PGN viewer.
"""

import json
import logging
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

import yaml

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from flask import Flask, render_template, jsonify, abort, request, redirect, session, url_for
from flask.sessions import SecureCookieSession, SecureCookieSessionInterface

from rating.rating_store import RatingStore, _CACHE_INVALIDATE_FILE
from rating.leaderboard import Leaderboard
from rating.joint_fit import fit_leaderboard
from game.pgn_logger import PGNLogger
from game.live_games import get_live_game_store
from game.stats_collector import StatsCollector
from web.timeline_chart import build_timeline_data
from web.cost_chart import get_cost_chart_html
from web.position_results import build_position_rows, get_position_benchmark_inputs, summarize_errors
from web.result_cache import ResultCache
from utils import is_reasoning_model
from model_metadata import metadata_changed_since
from rating.benchmark_recalculation import applied_generation as applied_benchmark_generation
from rating.rating_store import invalidate_cache as invalidate_rating_cache
from web.auth import (
    admin_api_required,
    admin_required,
    current_user,
    ensure_csrf_token,
    firebase_web_config,
    is_admin,
    safe_next_url,
    validate_csrf,
    verify_firebase_token,
)
from web.approved_players import get_approved_player_store
from web.approved_players import is_approved_player, player_api_required, player_required
from web.human_challenges import HumanChallengeError, record_human_challenge
from web.lichess import LichessLookupError, fetch_classical_snapshot
from web.memory_diagnostics import install_memory_diagnostics
from web.play_recovery import RecoveryError, get_play_recovery_store
from web.play_store import PlayConflict, get_active_play_store
from web.play_service import (
    ConfigurationError as PlayConfigurationError,
    GameStateError,
    ProviderError,
    game_view,
    human_draw_action,
    list_playable_models,
    play_human_move,
    start_game,
)

class PublicDataSessionInterface(SecureCookieSessionInterface):
    """Keep background public reads from reissuing a stale game cookie."""

    def should_set_cookie(self, app: Flask, session: SecureCookieSession) -> bool:
        public_read = request.method in {"GET", "HEAD"} and request.endpoint in {
            "api_live_games", "api_game", "api_games", "api_leaderboard", "api_positions", "api_play_state", "static",
        }
        if not session.modified and (public_read or request.endpoint == "api_play_recover"):
            return False
        return super().should_set_cookie(app, session)


app = Flask(__name__)
app.session_interface = PublicDataSessionInterface()
app.config.update(
    SECRET_KEY=os.environ.get("FLASK_SECRET_KEY"),
    PUBLIC_BASE_URL=(
        os.environ.get("WEB_APP_URL")
        or os.environ.get("RENDER_EXTERNAL_URL")
        or "https://chessbenchllm.onrender.com"
    ).rstrip("/"),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "").lower()
    in ("1", "true", "yes")
    or bool(os.environ.get("RENDER")),
    PERMANENT_SESSION_LIFETIME=30 * 24 * 60 * 60,
    SESSION_REFRESH_EACH_REQUEST=True,
)

# Register custom Jinja filter for reasoning model detection
app.jinja_env.filters['is_reasoning'] = is_reasoning_model

# Completed games are written directly to Firestore by external schedulers.
_result_cache = ResultCache() if os.environ.get("RENDER") else None

# Leaderboard cache
_leaderboard_cache: list = []
_leaderboard_cache_time: float = 0
_leaderboard_benchmark_generation: int = 0
_leaderboard_result_revision = 0
_leaderboard_cache_min_games: int | None = None
_leaderboard_lock = threading.Lock()
_leaderboard_refreshing = False
_LEADERBOARD_CACHE_TTL = 86400  # 24 hours

# Games cache
_games_cache: list = []
_games_cache_time: float = 0
_games_result_revision = 0
_games_lock = threading.Lock()
_games_refreshing = False
_GAMES_CACHE_TTL = 86400  # 24 hours

# Data paths
DATA_DIR = Path(__file__).parent.parent / "data"
CONFIG_PATH = Path(__file__).parent.parent / "config" / "benchmark.yaml"
PRICING_PATH = Path(__file__).parent.parent / "config" / "pricing.json"
PUBLISH_DATES_PATH = DATA_DIR / "model_publish_dates.json"
RATINGS_PATH = DATA_DIR / "ratings.json"


def _human_game_display_aliases() -> dict[str, str]:
    """Load email-to-name aliases used only when presenting human games."""
    raw_aliases = os.environ.get("HUMAN_GAME_DISPLAY_ALIASES", "").strip()
    if not raw_aliases:
        return {}
    try:
        parsed = json.loads(raw_aliases)
    except json.JSONDecodeError:
        app.logger.warning("HUMAN_GAME_DISPLAY_ALIASES is not valid JSON")
        return {}
    if not isinstance(parsed, dict):
        app.logger.warning("HUMAN_GAME_DISPLAY_ALIASES must be a JSON object")
        return {}
    return {
        str(email).strip().casefold(): str(alias).strip()
        for email, alias in parsed.items()
        if str(email).strip() and str(alias).strip()
    }


def _display_player_ids(result) -> tuple[str, str]:
    """Return presentation IDs without changing persisted rating identities."""
    white_id = result.white_id
    black_id = result.black_id
    if getattr(result, "game_type", None) != "human_challenge":
        return white_id, black_id

    email = str(getattr(result, "human_email", "") or "").strip().casefold()
    alias = _human_game_display_aliases().get(email)
    username = str(getattr(result, "human_lichess_username", "") or "").strip()
    if not alias or not username:
        return white_id, black_id

    human_id = f"lichess:{username}".casefold()
    if str(white_id).casefold() == human_id:
        white_id = alias
    if str(black_id).casefold() == human_id:
        black_id = alias
    return white_id, black_id


def _should_invalidate_cache(cache_time: float) -> bool:
    """Check if cache should be invalidated based on data/config changes."""
    try:
        paths = (
            _CACHE_INVALIDATE_FILE,
            CONFIG_PATH,
            PRICING_PATH,
            PUBLISH_DATES_PATH,
        )
        return any(path.exists() and path.stat().st_mtime > cache_time for path in paths)
    except OSError:
        return False

# Configure logging
logging.basicConfig(level=logging.INFO)
install_memory_diagnostics(app)

def get_anchors_from_config() -> dict:
    """Load anchor IDs and ratings from config file.

    Only includes engines with anchor: true (default).
    Engines with anchor: false have updatable ratings and are not anchors.
    """
    try:
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        return {
            engine["player_id"]: engine["rating"]
            for engine in config.get("engines", [])
            if engine.get("anchor", True)  # Default to True for backwards compat
        }
    except Exception as e:
        app.logger.warning(f"Could not load anchors from config: {e}")
        return {}


def get_all_engine_ids_from_config() -> set:
    """Load all engine IDs from config (both anchor and non-anchor)."""
    try:
        with open(CONFIG_PATH) as f:
            config = yaml.safe_load(f)
        return {
            engine["player_id"]
            for engine in config.get("engines", [])
        }
    except Exception as e:
        app.logger.warning(f"Could not load engine IDs from config: {e}")
        return set()

# Game ID validation pattern (UUID format or alphanumeric with hyphens/underscores)
VALID_GAME_ID_PATTERN = re.compile(r'^[a-zA-Z0-9_-]+$')


def is_valid_game_id(game_id: str) -> bool:
    """Validate game_id to prevent path traversal attacks."""
    if not game_id or len(game_id) > 100:
        return False
    return bool(VALID_GAME_ID_PATTERN.match(game_id))


def get_leaderboard_data(min_games: int = 1, sort_by: str = "rating") -> list:
    """Get leaderboard data from rating store with thread-safe caching."""
    global _leaderboard_cache, _leaderboard_cache_time
    global _leaderboard_cache_min_games, _leaderboard_refreshing
    global _leaderboard_benchmark_generation, _leaderboard_result_revision

    # Fetch expired metadata before taking the page lock so slow upstream reads
    # do not block other threads from serving their cached leaderboard.
    metadata_changed = metadata_changed_since(_leaderboard_cache_time)
    benchmark_generation = applied_benchmark_generation()
    snapshot = _result_cache.read(_should_invalidate_cache) if _result_cache else None
    revision = snapshot.revision if snapshot else 0

    # Check cache under lock
    with _leaderboard_lock:
        cache_age = time.time() - _leaderboard_cache_time
        cache_valid = _leaderboard_cache and cache_age < _LEADERBOARD_CACHE_TTL
        cache_matches = _leaderboard_cache_min_games == min_games
        cache_valid = cache_valid and revision == _leaderboard_result_revision
        benchmark_changed = benchmark_generation != _leaderboard_benchmark_generation
        if benchmark_changed:
            invalidate_rating_cache()
        should_invalidate = benchmark_changed or metadata_changed or _should_invalidate_cache(_leaderboard_cache_time)

        if cache_valid and cache_matches and sort_by == "rating" and not should_invalidate:
            app.logger.debug(f"Using cached leaderboard data ({cache_age:.0f}s old)")
            return list(_leaderboard_cache)

        # Thundering herd prevention: if another thread is refreshing, return stale cache
        if _leaderboard_refreshing and _leaderboard_cache and cache_matches:
            app.logger.debug("Another thread is refreshing leaderboard, returning stale cache")
            return list(_leaderboard_cache)

        # Mark that we're refreshing
        _leaderboard_refreshing = True

    # Fetch data outside lock to avoid blocking other threads
    try:
        anchors = get_anchors_from_config()
        anchor_ids = set(anchors.keys())
        rating_store = RatingStore(path=str(RATINGS_PATH), anchor_ids=anchor_ids)

        # Ensure anchors exist in the store (preserves existing game stats if present)
        for anchor_id, rating in anchors.items():
            if not rating_store.has_player(anchor_id):
                rating_store.set_anchor(anchor_id, rating, auto_save=False)

        stats_collector = StatsCollector()
        results = list(snapshot.games) if snapshot else PGNLogger().load_all_results()
        with CONFIG_PATH.open() as config_file:
            engines = yaml.safe_load(config_file)["engines"]
        fit_leaderboard(rating_store, results, engines)
        stats_collector.add_results(results)

        leaderboard = Leaderboard(rating_store, stats_collector)
        result = leaderboard.get_leaderboard(min_games=min_games, sort_by=sort_by)

        # Mark all engine entries (anchor or not) so the UI can distinguish them from LLMs
        all_engine_ids = get_all_engine_ids_from_config()
        for entry in result:
            entry["is_engine"] = entry["player_id"] in all_engine_ids
            entry["rating_system"] = "joint_elo_shared_white"
            entry["rating_generation"] = benchmark_generation

        # Update cache under lock
        with _leaderboard_lock:
            if sort_by == "rating":
                _leaderboard_cache = result
                _leaderboard_cache_time = time.time()
                _leaderboard_benchmark_generation = benchmark_generation
                _leaderboard_result_revision = revision
                _leaderboard_cache_min_games = min_games
            _leaderboard_refreshing = False

        return result
    except Exception as e:
        app.logger.error(f"Error loading leaderboard: {e}")
        with _leaderboard_lock:
            _leaderboard_refreshing = False
            # Return cached data if available, even if expired
            if _leaderboard_cache and _leaderboard_cache_min_games == min_games:
                app.logger.info("Returning stale cached leaderboard data due to error")
                return list(_leaderboard_cache)
        return []


def get_all_games() -> list:
    """Get all games with metadata, with thread-safe caching."""
    global _games_cache, _games_cache_time, _games_refreshing, _games_result_revision

    snapshot = _result_cache.read(_should_invalidate_cache) if _result_cache else None
    revision = snapshot.revision if snapshot else 0

    # Check cache under lock
    with _games_lock:
        cache_age = time.time() - _games_cache_time
        cache_valid = _games_cache and cache_age < _GAMES_CACHE_TTL and revision == _games_result_revision
        should_invalidate = _should_invalidate_cache(_games_cache_time)

        if cache_valid and not should_invalidate:
            app.logger.debug(f"Using cached games data ({cache_age:.0f}s old)")
            return list(_games_cache)

        # Thundering herd prevention: if another thread is refreshing, return stale cache
        if _games_refreshing and _games_cache:
            app.logger.debug("Another thread is refreshing games, returning stale cache")
            return list(_games_cache)

        # Mark that we're refreshing
        _games_refreshing = True

    # Fetch data outside lock to avoid blocking other threads
    try:
        results = list(snapshot.games) if snapshot else PGNLogger().load_all_results()

        # Sort by date descending (most recent first)
        results.sort(key=lambda r: r.created_at or "", reverse=True)

        games = []
        for result in results:
            white_id, black_id = _display_player_ids(result)
            games.append({
                "game_id": result.game_id,
                "white": white_id,
                "black": black_id,
                "winner": result.winner,
                "termination": result.termination,
                "moves": math.ceil((result.moves or 0) / 2),
                "illegal_moves_white": result.illegal_moves_white or 0,
                "illegal_moves_black": result.illegal_moves_black or 0,
                "created_at": result.created_at,
            })

        # Update cache under lock
        with _games_lock:
            _games_cache = games
            _games_cache_time = time.time()
            _games_result_revision = revision
            _games_refreshing = False

        return games
    except Exception as e:
        app.logger.error(f"Error loading games: {e}")
        with _games_lock:
            _games_refreshing = False
            # Return cached data if available, even if expired
            if _games_cache:
                app.logger.info("Returning stale cached games data due to error")
                return list(_games_cache)
        return []


def get_game(game_id: str) -> dict | None:
    """Get a single game with PGN."""
    try:
        pgn_logger = PGNLogger()
        result = pgn_logger.load_result(game_id)

        if not result:
            return None

        pgn = pgn_logger.load_pgn(game_id)
        if not pgn:
            pgn = "[PGN file not found]"

        white_id, black_id = _display_player_ids(result)

        return {
            "game_id": result.game_id,
            "white": white_id,
            "black": black_id,
            "winner": result.winner,
            "termination": result.termination,
            "moves": math.ceil((result.moves or 0) / 2),
            "illegal_moves_white": result.illegal_moves_white or 0,
            "illegal_moves_black": result.illegal_moves_black or 0,
            "created_at": result.created_at,
            "pgn": pgn,
        }
    except Exception as e:
        app.logger.error(f"Error loading game {game_id}: {e}")
        return None


@app.after_request
def set_security_headers(response):
    """Add security headers to all responses."""
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['X-Frame-Options'] = 'DENY'
    response.headers['X-XSS-Protection'] = '1; mode=block'
    return response


@app.context_processor
def inject_auth_context():
    """Expose only safe authentication state to templates."""
    user = current_user()
    try:
        approved = is_approved_player(user, store=get_approved_player_store()) if user else False
    except Exception:
        approved = is_admin(user)
    return {
        "auth_user": user,
        "auth_is_admin": is_admin(),
        "auth_is_player": approved,
        "csrf_token": ensure_csrf_token() if app.secret_key else None,
    }


@app.route("/login")
def login():
    """Show Firebase Google login."""
    if not app.secret_key:
        abort(503, description="Login is not configured.")
    next_url = safe_next_url(request.args.get("next"))
    if current_user() is not None:
        return redirect(next_url)
    return render_template(
        "login.html",
        firebase_config=firebase_web_config(),
        next_url=next_url,
    )


@app.route("/api/auth/session", methods=["POST"])
def create_auth_session():
    """Exchange a verified Firebase ID token for a signed site session."""
    validate_csrf()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a valid login token."}), 400
    claims = verify_firebase_token(payload.get("id_token"))
    if not claims:
        return jsonify({"error": "Invalid or expired login token."}), 401

    email = str(claims.get("email") or "").strip().casefold()
    if claims.get("email_verified") is not True or not email:
        return jsonify({"error": "A verified email address is required."}), 403

    user = {
        "uid": str(claims.get("uid") or claims.get("sub") or ""),
        "email": email,
        "email_verified": True,
        "name": str(claims.get("name") or "")[:200],
        "picture": str(claims.get("picture") or "")[:1000],
    }
    if not user["uid"]:
        return jsonify({"error": "Login token is missing a user identifier."}), 401

    session.clear()
    session["user"] = user
    session["csrf_token"] = ensure_csrf_token()
    session.permanent = True
    return jsonify({
        "user": {
            "email": user["email"],
            "is_admin": is_admin(user),
            "name": user["name"],
            "picture": user["picture"],
        }
    })


@app.route("/logout", methods=["POST"])
def logout():
    """Clear the signed site session."""
    validate_csrf()
    session.clear()
    session["csrf_token"] = ensure_csrf_token()
    return redirect(url_for("index"))


@app.route("/admin/players")
@admin_required
def admin_players():
    """Manage the Google accounts allowed to play rated games."""
    players = get_approved_player_store().list_players()
    return render_template("approved_players.html", players=players)


@app.route("/api/admin/players", methods=["POST"])
@admin_api_required
def api_admin_players():
    """Approve one normalized Google account email."""
    validate_csrf()
    payload = request.get_json(silent=True) if request.is_json else request.form
    try:
        player = get_approved_player_store().approve(
            payload.get("email") if payload is not None else None,
            current_user()["email"],
        )
    except ValueError as error:
        if request.is_json:
            return jsonify({"error": str(error)}), 400
        abort(400, description=str(error))
    if request.is_json:
        return jsonify({"player": player}), 201
    return redirect(url_for("admin_players"))


@app.route("/api/admin/players/<path:email>", methods=["DELETE"])
@admin_api_required
def api_admin_remove_player(email):
    """Remove one account from the rated-player allowlist."""
    validate_csrf()
    removed = get_approved_player_store().remove(email)
    return jsonify({"removed": removed})


@app.route("/admin/players/<path:email>/remove", methods=["POST"])
@admin_required
def admin_remove_player_form(email):
    """HTML form fallback for removing an approved player."""
    validate_csrf()
    get_approved_player_store().remove(email)
    return redirect(url_for("admin_players"))


def _load_active_play() -> dict | None:
    """Read server state, importing this account's signed legacy game once."""
    return _load_active_play_snapshot()["state"]


def _load_active_play_snapshot() -> dict:
    """Read the saved game together with its server-side processing status."""
    snapshot = get_active_play_store().snapshot(
        current_user()["email"], session.get("admin_play_game"),
    )
    session.pop("admin_play_game", None)
    return snapshot


def _play_conflict(error: PlayConflict):
    snapshot = _load_active_play_snapshot()
    state = snapshot["state"]
    payload = {"error": str(error), "turn_pending": snapshot["turn_pending"]}
    if state:
        payload["game"] = game_view(state)
    return jsonify(payload), 409


def _persist_play_turn(claim, state):
    try:
        get_active_play_store().finish(claim, state)
    except PlayConflict as error:
        return _play_conflict(error)
    except Exception:
        app.logger.exception("Could not confirm saved human turn")
        return jsonify({"error": "Could not confirm the saved turn. Refresh the game before moving again."}), 503
    return None


def _score_finished_play(state: dict) -> None:
    """Publish only after the completed board has been durably saved."""
    if state.get("status") == "finished" and not state.get("rating_result"):
        result = record_human_challenge(state, current_user()["email"])
        get_active_play_store().annotate_rating(
            current_user()["email"], state["game_id"], result,
        )
        state["rating_result"] = result


@app.route("/play")
@app.route("/admin/play")
@player_required
def admin_play():
    """Approved-player arena backed by the account's authoritative saved game."""
    models = list_playable_models(CONFIG_PATH, os.environ)
    user = current_user()
    player_record = get_approved_player_store().get_player(user["email"])
    current_game = None
    turn_pending = False
    try:
        snapshot = _load_active_play_snapshot()
        state = snapshot["state"]
        turn_pending = snapshot["turn_pending"]
        if state:
            try:
                _score_finished_play(state)
            except Exception:
                app.logger.exception("Could not retry completed human challenge publication")
            current_game = game_view(state)
            try:
                current_game["recovery"] = get_play_recovery_store().lookup(state, user["email"])
            except Exception:
                app.logger.warning("Play recovery lookup unavailable")
    except Exception:
        app.logger.exception("Could not load saved human game")
        abort(503, description="Your saved game is temporarily unavailable. Please retry.")
    return render_template(
        "play.html", models=models, current_game=current_game, turn_pending=turn_pending,
        lichess_username=(player_record or {}).get("lichess_username", ""),
    )


@app.route("/api/play/state")
@player_api_required
def api_play_state():
    """Resume observing an account's existing turn without starting model work."""
    try:
        snapshot = _load_active_play_snapshot()
        state = snapshot["state"]
        if state and not snapshot["turn_pending"]:
            try:
                _score_finished_play(state)
            except Exception:
                app.logger.exception("Could not retry completed human challenge publication")
        response = jsonify({
            "game": game_view(state) if state else None,
            "turn_pending": snapshot["turn_pending"],
        })
    except Exception:
        app.logger.exception("Could not load saved human turn status")
        response = jsonify({"error": "Your saved turn is temporarily unavailable. Retrying…"})
        response.status_code = 503
    response.headers["Cache-Control"] = "private, no-store"
    return response


@app.route("/api/play/start", methods=["POST"])
@app.route("/api/admin/play/start", methods=["POST"])
@player_api_required
def api_admin_play_start():
    """Start a new game while excluding overlapping account turns."""
    validate_csrf()
    payload = request.get_json(silent=True) or {}
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a valid game setup."}), 400
    submitted_username = str(payload.get("lichess_username") or "").strip()
    player_record = get_approved_player_store().get_player(current_user()["email"])
    linked_username = str((player_record or {}).get("lichess_username") or "").strip()
    if linked_username and linked_username.casefold() != submitted_username.casefold():
        return jsonify({"error": "This account is already linked to a different Lichess username. Ask an administrator to reset it."}), 400
    claim = None
    try:
        previous = _load_active_play()
        if previous:
            _score_finished_play(previous)
        snapshot = fetch_classical_snapshot(submitted_username)
        get_approved_player_store().claim_lichess_username(
            current_user()["email"], snapshot.username, allow_missing=is_admin(),
        )
        claim = get_active_play_store().begin(current_user()["email"], {}, starting=True)
        with get_active_play_store().keep_alive(claim):
            state = start_game(
                payload.get("model_id"), payload.get("human_color"), CONFIG_PATH, os.environ,
                reasoning_effort=payload.get("reasoning_effort"), human_profile=snapshot.to_dict(),
            )
    except PlayConflict as error:
        return _play_conflict(error)
    except (LichessLookupError, PlayConfigurationError, GameStateError, ProviderError, ValueError) as error:
        if claim:
            failure = _persist_play_turn(claim, claim.state)
            if failure:
                return failure
        status = 502 if isinstance(error, ProviderError) else 400
        if isinstance(error, PlayConfigurationError) and not list_playable_models(CONFIG_PATH, os.environ):
            status = 503
        return jsonify({"error": str(error)}), status
    except Exception:
        if claim:
            failure = _persist_play_turn(claim, claim.state)
            if failure:
                return failure
        app.logger.exception("Could not start saved human game")
        return jsonify({"error": "Game storage is temporarily unavailable. Please retry."}), 503
    failure = _persist_play_turn(claim, state)
    if failure:
        return failure
    try:
        _score_finished_play(state)
    except Exception:
        app.logger.exception("Could not record rated human challenge")
        return jsonify({"error": "The completed game is saved, but its rating is pending. Refresh to retry.", "game": game_view(state)}), 503
    return jsonify({"game": game_view(state)})


@app.route("/api/play/recover", methods=["POST"])
@player_api_required
def api_play_recover():
    """Correct an approved turn under the same exclusive account claim."""
    validate_csrf()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("recovery_id"), str):
        return jsonify({"error": "Send a valid recovery request."}), 400
    claim = None
    try:
        _load_active_play()
        claim = get_active_play_store().begin(current_user()["email"], payload)
        restored = get_play_recovery_store().restore(claim.state, current_user()["email"], payload["recovery_id"])
    except PlayConflict as error:
        return _play_conflict(error)
    except RecoveryError as error:
        if claim:
            failure = _persist_play_turn(claim, claim.state)
            if failure:
                return failure
        return jsonify({"error": str(error)}), 409
    except Exception:
        if claim:
            failure = _persist_play_turn(claim, claim.state)
            if failure:
                return failure
        app.logger.exception("Could not restore approved play position")
        return jsonify({"error": "Recovery is temporarily unavailable. Please retry."}), 503
    failure = _persist_play_turn(claim, restored)
    if failure:
        return failure
    return jsonify({"game": game_view(restored)})


@app.route("/api/play/move", methods=["POST"])
@app.route("/api/admin/play/move", methods=["POST"])
@player_api_required
def api_admin_play_move():
    """Apply a move only to the exact server position displayed by the client."""
    validate_csrf()
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Send a valid move."}), 400
    claim = None
    try:
        if _load_active_play() is None:
            return jsonify({"error": "Start a new game first."}), 400
        claim = get_active_play_store().begin(current_user()["email"], payload)
        with get_active_play_store().keep_alive(claim):
            action = payload.get("action", "move")
            if action in ("accept_draw", "decline_draw"):
                updated = human_draw_action(claim.state, action, CONFIG_PATH, os.environ)
            elif action == "move":
                updated = play_human_move(
                    claim.state, payload.get("move"), CONFIG_PATH, os.environ,
                    offer_draw=payload.get("offer_draw", False),
                )
            else:
                raise GameStateError("Choose a valid game action.")
    except PlayConflict as error:
        return _play_conflict(error)
    except (PlayConfigurationError, GameStateError, ProviderError) as error:
        state = claim.state if claim else None
        if claim:
            if isinstance(error, ProviderError) and error.accounting_state is not None:
                state = dict(state, **error.accounting_state)
            failure = _persist_play_turn(claim, state)
            if failure:
                return failure
        body = {"error": str(error)}
        if state:
            body["game"] = game_view(state)
        return jsonify(body), 502 if isinstance(error, ProviderError) else 400
    except Exception:
        if claim:
            failure = _persist_play_turn(claim, claim.state)
            if failure:
                return failure
        app.logger.exception("Could not apply saved human move")
        return jsonify({"error": "Game storage is temporarily unavailable. Please retry."}), 503
    failure = _persist_play_turn(claim, updated)
    if failure:
        return failure
    try:
        _score_finished_play(updated)
    except Exception:
        app.logger.exception("Could not record rated human challenge")
        return jsonify({"error": "The completed game is saved, but its rating is pending. Refresh to retry.", "game": game_view(updated)}), 503
    return jsonify({"game": game_view(updated)})


@app.route("/")
def index():
    """Redirect to leaderboard."""
    return render_template("leaderboard.html", leaderboard=get_leaderboard_data(min_games=1))


@app.route("/live")
def live_games():
    """Public live viewer; historical data is loaded only by its own pages."""
    return render_template("live.html")


@app.route("/api/live-games")
def api_live_games():
    """Public ephemeral snapshots, with outages distinct from an empty list."""
    try:
        response = jsonify({"games": get_live_game_store().list_games()})
    except Exception:
        app.logger.warning("Live games storage unavailable")
        response = jsonify({"error": "Live games are temporarily unavailable."})
        response.status_code = 503
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/leaderboard")
def leaderboard():
    """Show leaderboard page."""
    return render_template("leaderboard.html", leaderboard=get_leaderboard_data(min_games=1))


@app.route("/games")
def games():
    """Show game library."""
    GAMES_PER_PAGE = 10

    all_games = get_all_games()
    model_filter = request.args.get('model', '').strip()
    if len(model_filter) > 200:
        abort(400)

    # Validate page parameter
    try:
        page = int(request.args.get('page', 1))
        if page < 1:
            page = 1
    except (ValueError, TypeError):
        page = 1

    # Collect all unique models for the dropdown
    all_models = sorted(set(g['white'] for g in all_games) | set(g['black'] for g in all_games))

    if model_filter:
        filtered_games = [g for g in all_games if g['white'] == model_filter or g['black'] == model_filter]
    else:
        filtered_games = all_games

    # Calculate pagination
    total_games = len(filtered_games)
    total_pages = max(1, math.ceil(total_games / GAMES_PER_PAGE))

    # Clamp page to valid range
    if page > total_pages:
        page = total_pages

    # Slice games for current page
    start_idx = (page - 1) * GAMES_PER_PAGE
    end_idx = start_idx + GAMES_PER_PAGE
    paginated_games = filtered_games[start_idx:end_idx]

    return render_template(
        "games.html",
        filtered_games=paginated_games,
        all_models=all_models,
        model_filter=model_filter,
        page=page,
        total_pages=total_pages,
        total_games=total_games,
    )


@app.route("/methodology")
def methodology():
    """Show methodology page."""
    return render_template("methodology.html")


@app.route("/timeline")
def timeline():
    """Show timeline visualization."""
    leaderboard_data = get_leaderboard_data(min_games=5)
    return render_template("timeline.html", timeline=build_timeline_data(leaderboard_data))


@app.route("/cost")
def cost():
    """Show cost vs rating visualization."""
    leaderboard_data = get_leaderboard_data(min_games=5)
    chart_html = get_cost_chart_html(leaderboard_data)
    return render_template("cost.html", chart_html=chart_html)


def get_position_rows() -> list | None:
    """Position-benchmark rows joined with current game ratings, or None if unavailable."""
    inputs = get_position_benchmark_inputs(_should_invalidate_cache)
    if inputs is None:
        return None
    return build_position_rows(
        inputs,
        get_leaderboard_data(min_games=1),
        engine_ids=get_all_engine_ids_from_config(),
    )


@app.route("/positions")
def positions():
    """Show position benchmark results."""
    rows = get_position_rows()
    return render_template(
        "positions.html",
        rows=rows or [],
        unavailable=rows is None,
        error_stats=summarize_errors(r for r in (rows or []) if r["is_current"]),
    )


@app.route("/game/<game_id>")
def game(game_id: str):
    """Show individual game viewer."""
    if not is_valid_game_id(game_id):
        abort(400)  # Bad request for invalid game_id
    game_data = get_game(game_id)
    if not game_data:
        abort(404)
    return render_template("game.html", game=game_data)


# API endpoints for dynamic updates
@app.route("/api/invalidate-cache", methods=["POST"])
def api_invalidate_cache():
    """Invalidate the leaderboard cache for ALL workers by touching signal file."""
    from rating.rating_store import invalidate_cache as touch_signal_file

    # Require secret token (header only, not query param to avoid log leakage)
    expected_token = os.environ.get("CACHE_INVALIDATE_TOKEN")
    if not expected_token:
        app.logger.error("CACHE_INVALIDATE_TOKEN not configured")
        abort(500)
    provided_token = request.headers.get("X-Cache-Token")
    if provided_token != expected_token:
        abort(403)

    # Touch the signal file - all workers share this filesystem and will see it
    touch_signal_file()
    app.logger.info("Cache invalidation signal file touched - all workers will refresh")
    return jsonify({"status": "ok", "message": "Cache invalidated for all workers"})


@app.route("/api/leaderboard")
def api_leaderboard():
    """Get leaderboard as JSON."""
    return jsonify(get_leaderboard_data())


@app.route("/api/games")
def api_games():
    """Get all games as JSON."""
    return jsonify(get_all_games())


@app.route("/api/positions")
def api_positions():
    """Get position benchmark results as JSON."""
    rows = get_position_rows()
    if rows is None:
        return jsonify({"error": "Position benchmark results are unavailable."}), 503
    return jsonify(rows)


@app.route("/api/game/<game_id>")
def api_game(game_id: str):
    """Get single game as JSON."""
    if not is_valid_game_id(game_id):
        abort(400)
    game_data = get_game(game_id)
    if not game_data:
        abort(404)
    return jsonify(game_data)


if __name__ == "__main__":
    debug_mode = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    app.run(debug=debug_mode, port=5000)
