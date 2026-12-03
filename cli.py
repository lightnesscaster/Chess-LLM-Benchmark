#!/usr/bin/env python3
"""
CLI for the Chess LLM Benchmark.

Commands:
- run: Run the benchmark
- leaderboard: Show current leaderboard
- manual: Run a manual game
"""

import argparse
import asyncio
import hashlib
import json
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path

import requests
import yaml

from engines.stockfish_engine import StockfishEngine
from engines.maia_engine import MaiaEngine
from engines.nnue_engine import NNUEEngine
from engines.leela_engine import LeelaEngine
from engines.random_engine import RandomEngine
from engines.survival_engine import SurvivalEngine
from engines.uci_engine import UCIEngine
from llm.openrouter_client import OpenRouterPlayer
from llm.openrouter_completion_client import OpenRouterCompletionPlayer
from llm.gemini_client import GeminiPlayer
from llm.codex_subagent_client import CodexSubagentPlayer
from llm.claude_code_client import ClaudeCodePlayer
from game.game_runner import GameRunner
from game.pgn_logger import PGNLogger
from game.stats_collector import StatsCollector
from game.match_scheduler import MatchScheduler
from utils import is_reasoning_model, resolve_player_id
from rating.glicko2 import Glicko2System, PlayerRating
from rating.anchor_history import anchor_rating_at
from rating.rating_store import RatingStore, invalidate_cache, BENCHMARK_SEED_RD
from rating.leaderboard import Leaderboard
from rating.joint_fit import (
    LEGAL_MOVE_THRESHOLD_LOW, LEGAL_MOVE_THRESHOLD_MED, LOW_LEGAL_MOVE_RATING,
    NON_REASONING_START_RATING, REASONING_START_RATING, fit_leaderboard,
)
from position_benchmark.predictions import predict_rating_from_model_data_with_supplement
from position_benchmark.layout import (
    BLUNDER_POSITIONS_PATH,
    BLUNDER_RESULTS_PATH,
    CORE_POSITIONS_PATH,
    CORE_RESULTS_PATH,
    GAME_LIKE_POSITIONS_PATH,
    GAME_LIKE_RESULTS_PATH,
    STABILITY_RESULTS_PATH,
)

# Manual-game engine presets; NNUE presets are the player_ids of their benchmark.yaml entries.
NNUE_PRESETS = ["stockfish-nnue-pure", "stockfish-nnue-depth1"]
# Leela presets are likewise the player_ids of their benchmark.yaml entries.
LEELA_PRESETS = ["leela-791556-policy", "leela-791556-value"]
ENGINE_PRESETS = [
    "stockfish", "maia-1100", "maia-1900", "random", "eubos", "survival", *NNUE_PRESETS, *LEELA_PRESETS,
]


def load_benchmark_predictions() -> dict:
    """
    Load position benchmark results and compute predicted ratings.

    Same production predictor as rating_store._load_benchmark_predictions():
    current history-replay equal-position rows, optionally capped by a fresh
    game-like supplemental panel when available.
      rating = 1298.57 - 200.43*log(eq_cpl+1) + 15.39*best_pct + 5.85*surv_40

    Returns:
        Dict mapping model name to predicted rating, or empty dict if files missing.
    """
    results_path = CORE_RESULTS_PATH
    positions_path = CORE_POSITIONS_PATH
    blunder_results_path = BLUNDER_RESULTS_PATH
    blunder_positions_path = BLUNDER_POSITIONS_PATH
    game_like_results_path = GAME_LIKE_RESULTS_PATH
    game_like_positions_path = GAME_LIKE_POSITIONS_PATH
    stability_results_path = STABILITY_RESULTS_PATH

    if not results_path.exists() or not positions_path.exists():
        return {}

    try:
        with open(results_path) as f:
            results_data = json.load(f)
        with open(positions_path) as f:
            positions_data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}

    positions = positions_data.get("positions", [])
    blunder_results_data = None
    blunder_positions = None
    game_like_results_data = None
    game_like_positions = None
    stability_results_data = None
    if blunder_results_path.exists() and blunder_positions_path.exists():
        try:
            with open(blunder_results_path) as f:
                blunder_results_data = json.load(f)
            with open(blunder_positions_path) as f:
                blunder_positions_data = json.load(f)
            blunder_positions = blunder_positions_data.get("positions", [])
        except (json.JSONDecodeError, OSError):
            blunder_results_data = None
            blunder_positions = None
    if game_like_results_path.exists() and game_like_positions_path.exists():
        try:
            with open(game_like_results_path) as f:
                game_like_results_data = json.load(f)
            with open(game_like_positions_path) as f:
                game_like_positions_data = json.load(f)
            game_like_positions = game_like_positions_data.get("positions", [])
        except (json.JSONDecodeError, OSError):
            game_like_results_data = None
            game_like_positions = None
    if stability_results_path.exists():
        try:
            with open(stability_results_path) as f:
                stability_results_data = json.load(f)
        except (json.JSONDecodeError, OSError):
            stability_results_data = None

    predictions = {}
    for model_name, model_data in results_data.items():
        predicted = predict_rating_from_model_data_with_supplement(
            model_data,
            positions,
            blunder_model_data=(
                blunder_results_data.get(model_name)
                if isinstance(blunder_results_data, dict)
                else None
            ),
            blunder_positions=blunder_positions,
            game_like_model_data=(
                game_like_results_data.get(model_name)
                if isinstance(game_like_results_data, dict)
                else None
            ),
            game_like_positions=game_like_positions,
            stability_probe_model_data=(
                stability_results_data.get(model_name)
                if isinstance(stability_results_data, dict)
                else None
            ),
            require_ready=True,
        )
        if predicted is not None:
            predictions[model_name] = predicted

    return predictions


def invalidate_remote_cache():
    """Invalidate cache on remote web server and locally."""
    # Local file-based invalidation (for local dev)
    invalidate_cache()

    # Remote API invalidation (for production)
    web_url = os.environ.get("WEB_APP_URL")
    if not web_url:
        return

    token = os.environ.get("CACHE_INVALIDATE_TOKEN")
    try:
        headers = {"X-Cache-Token": token} if token else {}
        resp = requests.post(f"{web_url}/api/invalidate-cache", headers=headers, timeout=10)
        if resp.status_code == 200:
            print(f"Remote cache invalidated: {web_url}")
        else:
            print(f"Warning: Failed to invalidate remote cache (HTTP {resp.status_code})")
    except requests.RequestException as e:
        print(f"Warning: Failed to invalidate remote cache: {e}")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def uci_engine_from_config(engine_cfg: dict, rating: float) -> UCIEngine:
    """Build a UCI engine from its benchmark.yaml entry."""
    return UCIEngine(
        player_id=engine_cfg["player_id"],
        rating=rating,
        engine_path=engine_cfg["path"],
        move_time=engine_cfg.get("move_time"),
        nodes=engine_cfg.get("nodes"),
        depth=engine_cfg.get("depth"),
        initial_time=engine_cfg.get("initial_time"),
        increment=engine_cfg.get("increment"),
        options=engine_cfg.get("options"),
        time_scale=engine_cfg.get("time_scale", 1.0),
        time_controls=engine_cfg.get("time_controls"),
        reference_nps=engine_cfg.get("reference_nps"),
    )


def nnue_engine_from_config(engine_cfg: dict, rating: float) -> NNUEEngine:
    """Build a no-search Stockfish NNUE engine from its benchmark.yaml entry."""
    return NNUEEngine(
        player_id=engine_cfg["player_id"],
        rating=rating,
        stockfish_path=engine_cfg["path"],
        mode=engine_cfg.get("mode", "pure"),
        opening_book_path=engine_cfg.get("opening_book_path"),
        book_plies=engine_cfg.get("book_plies", 10),
        seed=engine_cfg.get("seed"),
    )


def leela_engine_from_config(engine_cfg: dict, rating: float) -> LeelaEngine:
    """Build a no-search Leela engine from its benchmark.yaml entry."""
    return LeelaEngine(
        player_id=engine_cfg["player_id"],
        rating=rating,
        weights_path=engine_cfg["weights_path"],
        mode=engine_cfg.get("mode", "policy"),
        backend=engine_cfg.get("backend"),
        backend_options=engine_cfg.get("backend_options"),
        opening_book_path=engine_cfg.get("opening_book_path"),
        book_plies=engine_cfg.get("book_plies", 10),
        seed=engine_cfg.get("seed"),
    )


def create_engines(config: dict) -> tuple[dict, set, set]:
    """Create engine players from config.

    Returns:
        Tuple of (engines dict, anchor_ids set, ghost_ids set)
        Engines with anchor: false are not included in anchor_ids.
        Engines with ghost: true are included in ghost_ids (opponents don't get rating updates).
    """
    engines = {}
    anchor_ids = set()
    ghost_ids = set()

    for i, engine_cfg in enumerate(config.get("engines", [])):
        if "player_id" not in engine_cfg:
            raise ValueError(f"Engine {i+1} missing required 'player_id' field")
        if "rating" not in engine_cfg:
            raise ValueError(f"Engine '{engine_cfg['player_id']}' missing required 'rating' field")

        engine_type = engine_cfg.get("type", "stockfish")
        player_id = engine_cfg["player_id"]
        rating = engine_cfg["rating"]
        is_anchor = engine_cfg.get("anchor", True)  # Default to True for backwards compat

        if engine_type == "stockfish":
            engines[player_id] = StockfishEngine(
                player_id=player_id,
                rating=rating,
                engine_path=engine_cfg.get("path", "stockfish"),
                skill_level=engine_cfg.get("skill_level", 20),
                move_time=engine_cfg.get("move_time"),
                nodes=engine_cfg.get("nodes"),
                depth=engine_cfg.get("depth"),
            )
        elif engine_type == "maia":
            engines[player_id] = MaiaEngine(
                player_id=player_id,
                rating=rating,
                lc0_path=engine_cfg.get("lc0_path", "lc0"),
                weights_path=engine_cfg.get("weights_path"),
                nodes=engine_cfg.get("nodes", 1),
            )
        elif engine_type == "random":
            engines[player_id] = RandomEngine(
                player_id=player_id,
                rating=rating,
                seed=engine_cfg.get("seed"),
            )
        elif engine_type == "uci":
            if "path" not in engine_cfg:
                raise ValueError(f"UCI engine '{player_id}' missing required 'path' field")
            engines[player_id] = uci_engine_from_config(engine_cfg, rating)
        elif engine_type == "nnue":
            if "path" not in engine_cfg:
                raise ValueError(f"NNUE engine '{player_id}' missing required 'path' field")
            engines[player_id] = nnue_engine_from_config(engine_cfg, rating)
        elif engine_type == "leela":
            if "weights_path" not in engine_cfg:
                raise ValueError(f"Leela engine '{player_id}' missing required 'weights_path' field")
            engines[player_id] = leela_engine_from_config(engine_cfg, rating)
        elif engine_type == "survival":
            engines[player_id] = SurvivalEngine(
                player_id=player_id,
                rating=rating,
                stockfish_path=engine_cfg.get("stockfish_path", "stockfish"),
                opening_book_path=engine_cfg.get("opening_book_path"),
                book_draw_threshold=engine_cfg.get("book_draw_threshold", 0.10),
                base_depth=engine_cfg.get("base_depth", 12),
                blunder_threshold=engine_cfg.get("blunder_threshold", 3.0),
                seed=engine_cfg.get("seed"),
            )

        # Track anchors (engines with fixed ratings)
        if is_anchor:
            anchor_ids.add(player_id)

        # Track ghosts (engines whose opponents don't get rating updates)
        is_ghost = engine_cfg.get("ghost", False)
        if is_ghost:
            ghost_ids.add(player_id)

    return engines, anchor_ids, ghost_ids


def create_llm_players(config: dict, api_key: str = None, api_backend: str = "openrouter") -> tuple[dict, set]:
    """Create LLM players from config.

    Returns:
        Tuple of (players dict, set of reasoning model player IDs)
    """
    players = {}
    reasoning_ids = set()

    for llm_cfg in config.get("llms", []):
        if llm_cfg.get("unavailable") is True:
            continue
        configured_api = llm_cfg.get("api", "openrouter")
        if api_backend == "codex" and configured_api != "codex":
            continue
        if api_backend == "gemini" and configured_api != "gemini":
            continue
        if (
            api_backend == "openrouter"
            and configured_api in {"codex", "gemini"}
        ):
            continue

        player_id = llm_cfg["player_id"]
        model_name = llm_cfg["model_name"]
        reasoning_effort = llm_cfg.get("reasoning_effort")
        reasoning_max_tokens = llm_cfg.get("reasoning_max_tokens")
        reasoning = llm_cfg.get("reasoning")  # None = not set, True = enable, False = disable

        # Validate no conflicting reasoning settings
        if reasoning is False and reasoning_effort is not None:
            raise ValueError(
                f"Model '{player_id}': reasoning=false conflicts with reasoning_effort={reasoning_effort}"
            )
        if reasoning_effort is not None and reasoning_max_tokens is not None:
            raise ValueError(
                f"Model '{player_id}': cannot set both reasoning_effort and reasoning_max_tokens"
            )

        # Append reasoning effort to player_id if set and not already included
        player_id = resolve_player_id(player_id, reasoning_effort)

        if llm_cfg.get("api") == "codex":
            players[player_id] = CodexSubagentPlayer(
                player_id=player_id,
                model_name=llm_cfg.get("codex_model_name") or model_name,
                reasoning_effort=reasoning_effort or llm_cfg.get("codex_reasoning_effort", "medium"),
                codex_command=llm_cfg.get("codex_command", "codex"),
                timeout=llm_cfg.get("timeout", 600),
                max_retries=llm_cfg.get("codex_max_retries", 2),
                max_concurrent=llm_cfg.get("codex_max_concurrent"),
                sandbox=llm_cfg.get("codex_sandbox", "read-only"),
                ignore_rules=llm_cfg.get("codex_ignore_rules", True),
                ephemeral=llm_cfg.get("codex_ephemeral", True),
                include_legal_moves=llm_cfg.get("codex_include_legal_moves", False),
                extra_args=llm_cfg.get("codex_extra_args"),
                working_dir=llm_cfg.get("codex_working_dir"),
            )
        elif configured_api == "gemini" or api_backend == "gemini":
            # Strip google/ prefix for direct Gemini API
            gemini_model = model_name.removeprefix("google/")
            players[player_id] = GeminiPlayer(
                player_id=player_id,
                model_name=gemini_model,
                api_key=api_key,
                temperature=llm_cfg.get("temperature", 0.0),
                reasoning=reasoning,
                reasoning_effort=reasoning_effort,
                timeout=llm_cfg.get("timeout", 600),
            )
        elif llm_cfg.get("api") == "completion":
            players[player_id] = OpenRouterCompletionPlayer(
                player_id=player_id,
                model_name=model_name,
                api_key=api_key,
                temperature=llm_cfg.get("temperature", 0.0),
                max_tokens=llm_cfg.get("max_tokens", 10),
                provider_order=llm_cfg.get("provider_order"),
                provider_ignore=llm_cfg.get("provider_ignore"),
                timeout=llm_cfg.get("timeout", 600),
            )
        else:
            players[player_id] = OpenRouterPlayer(
                player_id=player_id,
                model_name=model_name,
                api_key=api_key,
                temperature=llm_cfg.get("temperature", 0.0),
                max_tokens=llm_cfg.get("max_tokens", 0),
                reasoning=reasoning,
                reasoning_effort=reasoning_effort,
                reasoning_max_tokens=reasoning_max_tokens,
                provider_order=llm_cfg.get("provider_order"),
                provider_ignore=llm_cfg.get("provider_ignore"),
                timeout=llm_cfg.get("timeout", 600),
            )

        # Track reasoning models:
        # 1. Has reasoning_effort set, OR
        # 2. Has reasoning=True, OR
        # 3. Matches naming convention (unless reasoning is explicitly False)
        if reasoning_effort is not None or reasoning_max_tokens is not None or reasoning is True:
            reasoning_ids.add(player_id)
        elif reasoning is not False and is_reasoning_model(player_id):
            reasoning_ids.add(player_id)

    return players, reasoning_ids


async def run_benchmark(args):
    """Run the benchmark."""
    # Load config
    config = load_config(args.config)

    if getattr(args, "acquisition_plan", False):
        from scripts.plan_benchmark_acquisition import run_preflight

        run_preflight(
            config_path=Path(args.config),
            api_backend=getattr(args, "api", "openrouter"),
            max_cost=args.max_cost,
        )
        return 0

    # Get API key based on backend
    api_backend = getattr(args, "api", "openrouter")
    if api_backend == "gemini":
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("Error: Gemini API key required. Set GEMINI_API_KEY or use --api-key")
            return 1
    elif api_backend == "codex":
        api_key = None
    else:
        api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            print("Error: OpenRouter API key required. Set OPENROUTER_API_KEY or use --api-key")
            return 1

    # Create players
    engines, anchor_ids, ghost_ids = create_engines(config)
    llm_players, reasoning_ids = create_llm_players(config, api_key, api_backend)
    if getattr(args, "players", None):
        unknown = [pid for pid in args.players if pid not in llm_players]
        if unknown:
            print(f"Error: unknown player(s) for --api {api_backend}: {', '.join(unknown)}")
            print("Available: " + ", ".join(sorted(llm_players)))
            for llm in llm_players.values():
                await llm.close()
            for engine in engines.values():
                engine.close()
            return 1
        for pid in set(llm_players) - set(args.players):
            await llm_players.pop(pid).close()
        print(f"Restricting run to: {', '.join(args.players)}")
    all_players = {**engines, **llm_players}

    # Set up rating store with anchors and ghosts
    rating_store = RatingStore(path="data/ratings.json", anchor_ids=anchor_ids, ghost_ids=ghost_ids)

    # Initialize anchor ratings (only for engines with anchor: true)
    for engine_id in anchor_ids:
        rating_store.set_anchor(engine_id, engines[engine_id].rating)

    # Initialize non-anchor engine ratings (rating can change)
    for engine_id, engine in engines.items():
        if engine_id not in anchor_ids and not rating_store.has_player(engine_id):
            rating_store.set(PlayerRating(
                player_id=engine_id,
                rating=engine.rating,  # Start at configured rating
                rating_deviation=350,  # High RD for new players
                volatility=0.06,       # Standard starting volatility
                games_played=0,
                unclamped_rating=engine.rating,
            ))

    # Create components
    glicko = Glicko2System()
    pgn_logger = PGNLogger()
    stats_collector = StatsCollector()
    stats_collector.add_results(pgn_logger.load_all_results())  # Load historical stats

    # Build llm_configs for position benchmark phase
    llm_configs = {}
    for cfg in config.get("llms", []):
        pid = resolve_player_id(cfg["player_id"], cfg.get("reasoning_effort"))
        llm_configs[pid] = cfg

    # Create scheduler
    scheduler = MatchScheduler(
        players=all_players,
        rating_store=rating_store,
        glicko=glicko,
        pgn_logger=pgn_logger,
        stats_collector=stats_collector,
        max_concurrent=config.get("benchmark", {}).get("max_concurrent", 4),
        max_moves=config.get("benchmark", {}).get("max_moves", 200),
        verbose=args.verbose,
        reasoning_ids=reasoning_ids,
        llm_configs=llm_configs,
    )

    try:
        # Run benchmark
        # Note: scheduler's anchor_ids = all engine opponents for LLMs to play against
        # This differs from RatingStore's anchor_ids (fixed-rating players only).
        # Rating updates use RatingStore.is_anchor() which excludes non-anchor engines.
        # Get max_cost: CLI > config > default
        max_cost = args.max_cost
        if max_cost is None:
            max_cost = config.get("benchmark", {}).get("max_cost")

        await scheduler.run_benchmark(
            llm_ids=list(llm_players.keys()),
            anchor_ids=list(engines.keys()),  # All engines, including non-anchor ones
            games_vs_anchor_per_color=config.get("benchmark", {}).get("games_vs_anchor_per_color", 10),
            games_vs_llm_per_color=config.get("benchmark", {}).get("games_vs_llm_per_color", 5),
            rating_threshold=config.get("benchmark", {}).get("rating_threshold"),
            max_cost=max_cost,
        )

        # Show leaderboard
        print("\n" + "=" * 85)
        print("FINAL LEADERBOARD")
        print("=" * 85)
        leaderboard = Leaderboard(rating_store, stats_collector)
        print(leaderboard.format_table(min_games=1))

    finally:
        # Clean up
        for engine in engines.values():
            engine.close()
        for llm in llm_players.values():
            await llm.close()

    # Invalidate web cache so leaderboard refreshes
    invalidate_remote_cache()

    return 0


async def show_leaderboard(args):
    """Show current leaderboard."""
    engines = load_config(str(Path(__file__).parent / "config/benchmark.yaml"))["engines"]
    anchors = {e["player_id"] for e in engines if e.get("anchor", True)}
    rating_store = RatingStore(path="data/ratings.json", anchor_ids=anchors)
    results = PGNLogger().load_all_results()
    fit_leaderboard(rating_store, results, engines)
    stats_collector = StatsCollector()
    stats_collector.add_results(results)

    leaderboard = Leaderboard(rating_store, stats_collector)
    print(leaderboard.format_table(min_games=args.min_games, sort_by=args.sort))

    return 0


def show_cap_holdout_status(args):
    """Show read-only progress toward the prospective stability-cap decision."""
    from position_benchmark.stability_cap_shadow import (
        POLICY_PATH,
        SHADOW_LEDGER_PATH,
    )
    from scripts.evaluate_stability_cap_holdout import evaluate

    policy = json.loads(POLICY_PATH.read_text())
    ratings_path = (
        args.ratings
        or Path(__file__).resolve().parent
        / policy["primary_target"]["default_path"]
    )
    if not ratings_path.exists():
        print("Prospective stability-cap holdout: awaiting game-only ratings")
        print(f"Production effect: none")
        print(f"Missing target: {ratings_path}")
        print(f"Refresh: {policy['primary_target']['refresh_command']}")
        return 0

    analysis = evaluate(
        policy_path=POLICY_PATH,
        ledger_path=SHADOW_LEDGER_PATH,
        ratings_path=ratings_path,
    )
    if args.json:
        print(json.dumps(analysis, indent=2))
        return 0

    coverage = analysis["coverage"]
    rows = analysis["rows"]
    affected = [row for row in rows if row["affected"]]
    pending_affected = [row for row in affected if not row["mature"]]
    gates = policy["coverage_gate"]
    print(f"Prospective stability-cap holdout: {analysis['status']}")
    print("Production effect: none")
    print(
        "Coverage: "
        f"{coverage['mature_holdout_configurations']}/"
        f"{gates['minimum_mature_holdout_configurations']} mature; "
        f"{coverage['affected_mature_configurations']}/"
        f"{gates['minimum_affected_holdout_configurations']} affected mature; "
        f"{len(coverage['affected_families'])}/"
        f"{gates['minimum_affected_families']} affected families; "
        f"{len(coverage['affected_labs'])}/"
        f"{gates['minimum_affected_labs']} affected labs"
    )
    print(
        f"Ledger: {len(rows)} prospective, {len(affected)} affected, "
        f"{len(pending_affected)} affected and still prioritized"
    )
    for row in sorted(
        pending_affected,
        key=lambda item: (
            int((item["target"] or {}).get("games", 0)),
            item["player_id"],
        ),
    ):
        target = row["target"] or {}
        print(
            f"  {row['player_id']}: games={target.get('games', 0)}, "
            f"games_rd={float(target.get('games_rd', 350.0)):.0f} "
            f"({row['maturity_reason']})"
        )
    return 0


async def recalculate_ratings(args, *, results_snapshot=None, benchmark_predictions=None,
                              production_seed_defaults: bool = False):
    """Replay saved games, optionally using production priors in an isolated store."""
    from datetime import datetime

    validation_output = getattr(args, "validation_output", None)
    validation_seed_rd = getattr(args, "validation_seed_rd", None)
    disable_benchmark_seeds = getattr(
        args, "validation_disable_benchmark_seeds", False
    )
    validation_mode = validation_output is not None or validation_seed_rd is not None
    if validation_mode and (validation_output is None or validation_seed_rd is None):
        print("Error: --validation-output and --validation-seed-rd must be used together")
        return 1
    if validation_seed_rd is not None and validation_seed_rd <= 0:
        print("Error: --validation-seed-rd must be positive")
        return 1
    if disable_benchmark_seeds and not validation_mode:
        print("Error: --validation-disable-benchmark-seeds requires validation mode")
        return 1
    if (results_snapshot is not None or benchmark_predictions is not None) and not validation_mode:
        print("Error: explicit recalculation snapshots require validation mode")
        return 1

    ratings_path = Path(validation_output or "data/ratings.json")
    production_ratings_path = (Path.cwd() / "data/ratings.json").resolve()
    if validation_mode and ratings_path.resolve() == production_ratings_path:
        print("Error: validation mode refuses to overwrite production data/ratings.json")
        return 1
    benchmark_seed_rd = validation_seed_rd or BENCHMARK_SEED_RD
    if validation_mode:
        print(
            f"Validation-only recalculation: benchmark seed RD={benchmark_seed_rd:.0f}, "
            f"benchmark seeds={'disabled' if disable_benchmark_seeds else 'enabled'}, "
            f"local output={ratings_path}"
        )

    # Load config for anchors
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Error: Config file not found: {args.config}")
        return 1
    except yaml.YAMLError as e:
        print(f"Error: Invalid YAML in config file: {e}")
        return 1

    # Build anchor map, non-anchor engine map, and ghost set from config
    anchors = {}
    anchor_configs = {}
    non_anchor_engines = {}
    ghost_ids = set()
    for i, engine_cfg in enumerate(config.get("engines", [])):
        if "player_id" not in engine_cfg:
            print(f"Error: Engine {i+1} missing required 'player_id' field")
            return 1
        if "rating" not in engine_cfg:
            print(f"Error: Engine '{engine_cfg['player_id']}' missing required 'rating' field")
            return 1
        player_id = engine_cfg["player_id"]
        # Separate anchors (fixed ratings) from non-anchors (updatable ratings)
        if engine_cfg.get("anchor", True):
            anchors[player_id] = engine_cfg["rating"]
            anchor_configs[player_id] = engine_cfg
        else:
            non_anchor_engines[player_id] = engine_cfg["rating"]
        # Track ghosts (opponents don't get rating updates)
        if engine_cfg.get("ghost", False):
            ghost_ids.add(player_id)

    if not anchors:
        print("Warning: No anchors (engines) defined in config")

    if args.verbose:
        print(f"Anchors: {anchors}")
        if ghost_ids:
            print(f"Ghosts (opponents don't get rating updates): {ghost_ids}")

    # Automated recalculation supplies one immutable input snapshot.
    results = (list(results_snapshot) if results_snapshot is not None
               else PGNLogger().load_all_results(verbose=args.verbose))

    if not results and not benchmark_predictions:
        print("No game results found in data/results/")
        return 1

    # Resolve history before reset/save so bad dates cannot erase stored ratings.
    anchor_ratings_by_game = {}
    for result in results:
        try:
            anchor_ratings_by_game[result.game_id] = {
                player_id: anchor_rating_at(anchor_configs[player_id], result.created_at)
                for player_id in (result.white_id, result.black_id)
                if player_id in anchor_configs
            }
        except (ValueError, TypeError, KeyError, AttributeError) as error:
            print(f"Error: cannot resolve anchor history for {result.game_id}: {error}")
            return 1

    # Sort by creation time for chronological processing (using datetime for robustness)
    invalid_timestamps = []

    def parse_timestamp(r):
        try:
            # Handle ISO format with timezone
            ts = r.created_at
            if ts:
                return datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            pass
        invalid_timestamps.append(r.game_id)
        return datetime.min  # Put invalid timestamps first

    results.sort(key=lambda result: (parse_timestamp(result), result.game_id or ""))
    validation_as_of = (
        results[-1].created_at
        if results and results[-1].created_at
        else "1970-01-01T00:00:00+00:00"
    )

    if invalid_timestamps and args.verbose:
        print(f"Warning: {len(invalid_timestamps)} result(s) with invalid timestamps (sorted to beginning)")

    if args.verbose:
        print(f"Found {len(results)} game results")

    # Initialize rating store with anchors and ghosts
    rating_store = RatingStore(
        path=str(ratings_path),
        anchor_ids=set(anchors.keys()),
        ghost_ids=ghost_ids,
        use_firestore=False if validation_mode else None,
        benchmark_seed_rd=None if production_seed_defaults else validation_seed_rd,
        use_benchmark_predictions=not disable_benchmark_seeds and benchmark_predictions is None,
    )

    # Always reset when recalculating to avoid double-counting
    rating_store.reset()
    if args.verbose:
        print("Reset existing ratings")

    # Set anchor ratings (batch save)
    for anchor_id, rating in anchors.items():
        rating_store.set_anchor(anchor_id, rating, auto_save=False)

    # Initialize non-anchor engines with their configured starting ratings
    for engine_id, rating in non_anchor_engines.items():
        rating_store.set(PlayerRating(
            player_id=engine_id,
            rating=rating,  # Start at configured rating
            rating_deviation=350,  # High RD for new players
            volatility=0.06,       # Standard starting volatility
            games_played=0,
            unclamped_rating=rating,
        ), auto_save=False)

    rating_store.save()

    glicko = Glicko2System()
    skipped = 0

    # Filter valid games first
    valid_games = []
    for result in results:
        if not result.white_id or not result.black_id:
            if args.verbose:
                print(f"Skipping: missing player ID")
            skipped += 1
            continue

        if result.white_id == result.black_id:
            if args.verbose:
                print(f"Skipping: player vs themselves")
            skipped += 1
            continue

        if result.winner not in ("white", "black", "draw"):
            print(f"Skipping: invalid winner value '{result.winner}'")
            skipped += 1
            continue

        # Determine scores
        if result.winner == "white":
            white_score, black_score = 1.0, 0.0
        elif result.winner == "black":
            white_score, black_score = 0.0, 1.0
        else:
            white_score, black_score = 0.5, 0.5

        fixed_white = None
        fixed_black = None
        if result.game_type == "human_challenge":
            human_id = f"lichess:{result.human_lichess_username or ''}"
            if (
                human_id not in {result.white_id, result.black_id}
                or result.human_rating is None
                or result.human_rating_deviation is None
                or not 0 < result.human_rating_deviation <= 500
            ):
                if args.verbose:
                    print(f"Skipping: invalid human snapshot for {result.game_id}")
                skipped += 1
                continue
            fixed_human = PlayerRating(
                player_id=human_id,
                rating=float(result.human_rating),
                rating_deviation=float(result.human_rating_deviation),
                games_rd=float(result.human_rating_deviation),
            )
            if result.white_id == human_id:
                fixed_white = fixed_human
            else:
                fixed_black = fixed_human

        valid_games.append({
            'game_id': result.game_id,
            'white_id': result.white_id,
            'black_id': result.black_id,
            'white_score': white_score,
            'black_score': black_score,
            'fixed_white': fixed_white,
            'fixed_black': fixed_black,
            'anchor_ratings': anchor_ratings_by_game[result.game_id],
        })

    if not valid_games and not benchmark_predictions:
        print("No valid games to process")
        return 1

    # Rating period configuration
    BATCH_SIZE = 1  # Games per rating period

    # Count actual games and W-L-D per player, get all unique player IDs
    all_players = set()
    actual_game_counts = {}
    actual_wld = {}  # {player_id: {'wins': N, 'losses': N, 'draws': N}}
    for game in valid_games:
        rated_ids = []
        if game['fixed_white'] is None:
            rated_ids.append(game['white_id'])
        if game['fixed_black'] is None:
            rated_ids.append(game['black_id'])
        for player_id in rated_ids:
            all_players.add(player_id)
            actual_game_counts[player_id] = actual_game_counts.get(player_id, 0) + 1
            actual_wld.setdefault(player_id, {'wins': 0, 'losses': 0, 'draws': 0})

        for player_id, score in (
            (game['white_id'], game['white_score']),
            (game['black_id'], game['black_score']),
        ):
            if player_id not in actual_wld:
                continue
            if score == 1.0:
                actual_wld[player_id]['wins'] += 1
            elif score == 0.0:
                actual_wld[player_id]['losses'] += 1
            else:
                actual_wld[player_id]['draws'] += 1

    # Create stats collector early to get legal move rates for initial ratings
    stats_collector = StatsCollector()
    stats_collector.add_results([
        result for result in results if result.game_type != "human_challenge"
    ])
    player_stats = stats_collector.get_player_stats()

    # Pre-initialize all non-anchor players with appropriate starting ratings
    # Priority: benchmark prediction > legal move rate heuristic > model type default
    benchmark_preds = (
        {} if disable_benchmark_seeds else
        (benchmark_predictions if benchmark_predictions is not None else load_benchmark_predictions())
    )
    # Explicit snapshots must also identify benchmark-backed priors during pass resets.
    rating_store._benchmark_predictions = dict(benchmark_preds)
    # Include models with benchmark predictions even if they haven't played games yet
    all_players |= set(benchmark_preds.keys())
    benchmark_count = 0
    low_legal_count = 0
    med_legal_count = 0
    reasoning_count = 0
    non_reasoning_count = 0
    for player_id in sorted(all_players):
        if not rating_store.is_anchor(player_id):
            # Check benchmark predictions first
            if player_id in benchmark_preds:
                start_rating = benchmark_preds[player_id]
                start_rd = benchmark_seed_rd
                benchmark_count += 1
            elif player_id in player_stats:
                # Fall back to legal move rate heuristic
                legal_move_rate = player_stats[player_id].get("legal_move_rate", 1.0)
                if legal_move_rate < LEGAL_MOVE_THRESHOLD_LOW:
                    start_rating = LOW_LEGAL_MOVE_RATING
                    low_legal_count += 1
                elif legal_move_rate < LEGAL_MOVE_THRESHOLD_MED:
                    start_rating = NON_REASONING_START_RATING
                    med_legal_count += 1
                elif is_reasoning_model(player_id):
                    start_rating = REASONING_START_RATING
                    reasoning_count += 1
                else:
                    start_rating = NON_REASONING_START_RATING
                    non_reasoning_count += 1
                start_rd = 350.0
            else:
                # Player has no stats yet - use model-type-based default
                if is_reasoning_model(player_id):
                    start_rating = REASONING_START_RATING
                    reasoning_count += 1
                else:
                    start_rating = NON_REASONING_START_RATING
                    non_reasoning_count += 1
                start_rd = 350.0

            rating_store.set(PlayerRating(
                player_id=player_id,
                rating=start_rating,
                rating_deviation=start_rd,
                volatility=0.06,
                games_rd=350.0,
            ), auto_save=False)
    rating_store.save()
    initial_player_ratings = {
        player_id: PlayerRating.from_dict(rating_store.get(player_id).to_dict())
        for player_id in sorted(all_players)
        if not rating_store.is_anchor(player_id)
    }
    if args.verbose:
        print(f"Initialized ratings:")
        if benchmark_count:
            print(f"  {benchmark_count} models from benchmark predictions (RD={benchmark_seed_rd:.0f})")
        if low_legal_count:
            print(f"  {low_legal_count} models with <{LEGAL_MOVE_THRESHOLD_LOW*100:.0f}% legal moves at {LOW_LEGAL_MOVE_RATING}")
        if med_legal_count:
            print(f"  {med_legal_count} models with {LEGAL_MOVE_THRESHOLD_LOW*100:.0f}%-{LEGAL_MOVE_THRESHOLD_MED*100:.0f}% legal moves at {NON_REASONING_START_RATING}")
        print(f"  {reasoning_count} reasoning models at {REASONING_START_RATING}")
        print(f"  {non_reasoning_count} non-reasoning models at {NON_REASONING_START_RATING}")

    # Split games into anchor games (calibration) and LLM-only games
    anchor_games = []
    llm_games = []
    for game in valid_games:
        if (
            game['fixed_white'] is not None
            or game['fixed_black'] is not None
            or rating_store.is_anchor(game['white_id'])
            or rating_store.is_anchor(game['black_id'])
        ):
            anchor_games.append(game)
        else:
            llm_games.append(game)

    # Stable pseudo-random order: appending games must not reshuffle history.
    # Keep the existing anchor-first calibration policy. SHA-256 is stable
    # across processes (unlike Python's hash) and independent of corpus size.
    def replay_order(game):
        game_id = game["game_id"]
        return hashlib.sha256(game_id.encode("utf-8")).digest(), game_id

    anchor_games.sort(key=replay_order)
    llm_games.sort(key=replay_order)

    # Multi-pass convergence settings. Between passes we snapshot ratings and
    # reset non-anchor/non-configured-engine ratings so new pass re-seeds with
    # updated cross-variant info (lower-effort sibling ratings). This lets a
    # higher-effort variant seeded before its lower-effort sibling pick up the
    # sibling's stronger rating on subsequent passes.
    max_passes = 3
    convergence_threshold = 30.0  # Stop when no rating changes by more than this

    # IDs that should NOT be reset between passes (fixed anchors + configured
    # starting engines).
    preserve_ids = set(anchors.keys()) | set(non_anchor_engines.keys())

    print(f"Processing {len(valid_games)} games in rating periods (batch size: {BATCH_SIZE})")
    print(f"  Anchor games: {len(anchor_games)} (calibration phase)")
    print(f"  LLM vs LLM games: {len(llm_games)}")
    print(f"  Max passes: {max_passes}, convergence threshold: {convergence_threshold}")

    def process_batch(batch_games):
        """Process a batch of games as a single rating period."""
        if not batch_games:
            return

        # Snapshot current ratings for this period
        period_ratings = {
            pid: rating_store.get(pid) for pid in sorted(all_players)
        }

        # Collect games per player
        player_games = defaultdict(lambda: {'opponents': [], 'scores': []})

        for game in batch_games:
            white_id, black_id = game['white_id'], game['black_id']
            white_rating = game['fixed_white'] or period_ratings[white_id]
            black_rating = game['fixed_black'] or period_ratings[black_id]
            # Copy the anchor for this game; keep its current leaderboard value.
            if white_id in game['anchor_ratings']:
                white_rating = PlayerRating.from_dict(dict(
                    white_rating.to_dict(), rating=game['anchor_ratings'][white_id]))
            if black_id in game['anchor_ratings']:
                black_rating = PlayerRating.from_dict(dict(
                    black_rating.to_dict(), rating=game['anchor_ratings'][black_id]))

            # Update white's rating if: not an anchor AND opponent is not a ghost
            if (
                game['fixed_white'] is None
                and not rating_store.is_anchor(white_id)
                and not rating_store.is_ghost(black_id)
            ):
                player_games[white_id]['opponents'].append(black_rating)
                player_games[white_id]['scores'].append(game['white_score'])

            # Update black's rating if: not an anchor AND opponent is not a ghost
            if (
                game['fixed_black'] is None
                and not rating_store.is_anchor(black_id)
                and not rating_store.is_ghost(white_id)
            ):
                player_games[black_id]['opponents'].append(white_rating)
                player_games[black_id]['scores'].append(game['black_score'])

        # Update each player with their games from this period
        for player_id, games in player_games.items():
            player = period_ratings[player_id]
            new_player = glicko.update_rating(player, games['opponents'], games['scores'])
            rating_store.set(new_player, auto_save=False)

    def run_rating_periods():
        """Run one full pass of rating periods (anchor games first, then LLM games)."""
        # Phase 1: Process anchor games in batches (calibration)
        for i in range(0, len(anchor_games), BATCH_SIZE):
            batch = anchor_games[i:i + BATCH_SIZE]
            process_batch(batch)

        # Phase 2: Process LLM vs LLM games in batches
        for i in range(0, len(llm_games), BATCH_SIZE):
            batch = llm_games[i:i + BATCH_SIZE]
            process_batch(batch)

    # Multi-pass convergence loop
    previous_pass_end: Dict[str, float] = {}
    for pass_num in range(1, max_passes + 1):
        # On pass >1, snapshot current ratings (= previous pass end) and wipe
        # non-anchor/non-engine ratings so seeding re-runs with updated
        # lower-effort sibling info.
        if pass_num > 1:
            previous_pass_end = {
                pid: rating_store.get(pid).rating
                for pid in sorted(all_players)
            }
            rating_store.snapshot_for_pass(
                preserve_ids,
                reset_ratings=initial_player_ratings,
            )

        # Store ratings and RDs at start of pass (post-reset/reseed)
        pass_start_ratings = {
            pid: rating_store.get(pid).rating
            for pid in sorted(all_players)
        }
        pass_start_rds = {
            pid: rating_store.get(pid).rating_deviation
            for pid in sorted(all_players)
        }

        # Run all rating periods for this pass
        run_rating_periods()
        rating_store.save()

        # Check convergence: compare end of this pass to end of previous pass
        # (not to pass-start, since pass-start is a freshly-seeded state after
        # reset). Pass 1 has no previous pass, so always considered unconverged.
        MIN_GAMES_FOR_CONVERGENCE = 10
        MAX_RD_FOR_CONVERGENCE = 80
        max_change = 0.0
        max_change_player = None
        max_change_details = {}
        for pid in sorted(all_players):
            if rating_store.is_anchor(pid):
                continue
            player = rating_store.get(pid)
            games_played = actual_game_counts.get(pid, 0)
            if games_played < MIN_GAMES_FOR_CONVERGENCE:
                continue
            if player.rating_deviation > MAX_RD_FOR_CONVERGENCE:
                continue
            if pass_num == 1:
                # No previous pass to compare against — treat as unconverged.
                old_rating = pass_start_ratings[pid]
            else:
                old_rating = previous_pass_end.get(pid, pass_start_ratings[pid])
            new_rating = player.rating
            change = abs(new_rating - old_rating)
            if change > max_change:
                max_change = change
                max_change_player = pid
                max_change_details = {
                    'old': old_rating,
                    'new': new_rating,
                    'rd': player.rating_deviation,
                }

        if args.verbose and max_change_player:
            start_rd = pass_start_rds[max_change_player]
            print(f"Pass {pass_num}: max rating change = {max_change:.1f} "
                  f"({max_change_player}: {max_change_details['old']:.0f} -> {max_change_details['new']:.0f}, "
                  f"RD: {start_rd:.0f} -> {max_change_details['rd']:.0f})")
        else:
            print(f"Pass {pass_num}: max rating change = {max_change:.1f}")

        if pass_num > 1 and max_change < convergence_threshold:
            print(f"Converged after {pass_num} passes (max change {max_change:.1f} < {convergence_threshold})")
            break

    # Discard the inter-pass snapshot so it can't leak into later `get()`
    # seeding (e.g. from a long-lived web-app RatingStore instance).
    rating_store.clear_pass_snapshot()

    # Fix game counts and W-L-D to actual values (multi-pass inflates them for non-anchors)
    for pid in sorted(all_players):
        player = rating_store.get(pid)
        player.games_played = actual_game_counts.get(pid, 0)
        wld = actual_wld.get(pid, {'wins': 0, 'losses': 0, 'draws': 0})
        player.wins = wld['wins']
        player.losses = wld['losses']
        player.draws = wld['draws']
        if validation_mode:
            # Validation snapshots must be byte-reproducible. Rating updates
            # otherwise stamp wall-clock time even when every game and seed is
            # identical.
            player.last_updated = validation_as_of
        rating_store.set(player, auto_save=False)
    rating_store.save()

    # Compute and store frozen flags
    from game.freeze_checker import FreezeChecker
    reasoning_ids = set()
    for llm_cfg in config.get("llms", []):
        if llm_cfg.get("reasoning", False):
            reasoning_ids.add(llm_cfg["player_id"])
    engine_ids = set(anchors.keys()) | set(non_anchor_engines.keys())
    freeze_checker = FreezeChecker(rating_store, stats_collector, reasoning_ids, engine_ids)
    frozen_flags = freeze_checker.compute_frozen_flags()
    frozen_count = 0
    for player_id, is_frozen in frozen_flags.items():
        player = rating_store.get(player_id)
        player.is_frozen = is_frozen
        rating_store.set(player, auto_save=False)
        if is_frozen:
            frozen_count += 1
    rating_store.save()

    processed = len(valid_games)
    print(f"\nProcessed {processed} games" + (f" ({skipped} skipped)" if skipped else ""))
    print(f"Frozen models: {frozen_count}")
    print()

    # Show leaderboard (stats_collector already created earlier)
    leaderboard = Leaderboard(rating_store, stats_collector)
    if not getattr(args, "suppress_result_table", False):
        print(leaderboard.format_table(min_games=1))

    # Invalidate web cache so leaderboard refreshes
    if not validation_mode:
        invalidate_remote_cache()
    else:
        print(f"Validation ratings saved locally to {ratings_path}; production ratings were unchanged.")
        if disable_benchmark_seeds:
            from position_benchmark.stability_cap_shadow import POLICY_PATH
            from scripts.evaluate_stability_cap_holdout import (
                evaluate_and_write,
            )

            with POLICY_PATH.open() as handle:
                shadow_policy = json.load(handle)
            expected_target = (
                Path(__file__).resolve().parent
                / shadow_policy["primary_target"]["default_path"]
            ).resolve()
            if ratings_path.resolve() == expected_target:
                shadow_analysis = evaluate_and_write(
                    ratings_path=ratings_path,
                )
                print(
                    "Prospective stability-cap holdout updated: "
                    f"{shadow_analysis['status']} "
                    "(production effect: none)."
                )

    return 0


async def run_manual_game(args):
    """Run manual game(s)."""
    # Configure debug logging for survival engine if requested
    if args.debug_engine:
        logging.basicConfig(
            level=logging.DEBUG,
            format='%(message)s'
        )
        # Only enable debug for survival engine, suppress chess.engine noise
        logging.getLogger('engines.survival_engine').setLevel(logging.DEBUG)
        logging.getLogger('chess.engine').setLevel(logging.ERROR)

    # Validate arguments
    if args.games < 1:
        print("Error: --games must be at least 1")
        return 1

    resume_checkpoint = getattr(args, "resume_checkpoint", None)
    if resume_checkpoint is not None:
        if args.games != 1:
            print("Error: --resume-checkpoint requires --games 1")
            return 1
        if args.moves:
            print("Error: --resume-checkpoint cannot be combined with --moves")
            return 1
        if not args.save:
            print("Error: --resume-checkpoint cannot be combined with --no-save")
            return 1
        try:
            with Path(resume_checkpoint).open() as checkpoint_file:
                checkpoint = json.load(checkpoint_file)
            if not isinstance(checkpoint, dict):
                raise ValueError("expected a JSON object")
        except (OSError, UnicodeError, ValueError) as error:
            print(f"Error: cannot read resume checkpoint: {error}")
            return 1

    # Move history alone cannot reconstruct a clocked engine's remaining time.
    # Check presets before creating any client or contacting production.
    if args.moves:
        engine_types = {
            getattr(args, f"{side}_engine_type", None) or args.engine_type
            for side in ("white", "black")
            if getattr(args, f"{side}_engine")
        }
        if "eubos" in engine_types:
            engine_config = next(
                engine for engine in load_config(
                    str(Path(__file__).parent / "config/benchmark.yaml")
                )["engines"] if engine["player_id"] == "eubos"
            )
            if engine_config.get("initial_time") is not None or engine_config.get("time_controls"):
                print("Error: clocked-engine continuation requires --resume-checkpoint; --moves loses the clock")
                return 1

    # Get API key based on backend (engine-vs-engine games need none)
    api_backend = getattr(args, "api", "openrouter")
    if args.white_engine and args.black_engine:
        api_key = None
    elif api_backend == "gemini":
        api_key = args.api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            print("Error: Gemini API key required. Set GEMINI_API_KEY or use --api-key")
            return 1
    elif api_backend == "codex":
        api_key = None
    else:
        api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            print("Error: OpenRouter API key required. Set OPENROUTER_API_KEY or use --api-key")
            return 1

    # Validate reasoning settings don't conflict
    if args.white_reasoning is False and args.white_reasoning_effort is not None:
        print("Error: --white-no-reasoning conflicts with --white-reasoning-effort")
        return 1
    if args.black_reasoning is False and args.black_reasoning_effort is not None:
        print("Error: --black-no-reasoning conflicts with --black-reasoning-effort")
        return 1

    # Helper to create engine based on type
    def create_engine(engine_type):
        # Maia engine configurations
        maia_configs = {
            "maia-1100": {
                "weights": "maia-1100.pb.gz",
                "rating": 1628,
            },
            "maia-1900": {
                "weights": "maia-1900.pb.gz",
                "rating": 1816,
            },
        }

        if engine_type in maia_configs:
            config = maia_configs[engine_type]
            weights_path = Path(__file__).parent / config["weights"]
            return MaiaEngine(
                player_id=engine_type,
                rating=config["rating"],
                lc0_path=args.lc0_path,
                weights_path=str(weights_path),
                nodes=1,
            )
        elif engine_type == "random":
            return RandomEngine(
                player_id="random-bot",
                rating=400,
            )
        elif engine_type == "eubos":
            engine_config = next(
                engine for engine in load_config(str(Path(__file__).parent / "config/benchmark.yaml"))["engines"]
                if engine["player_id"] == "eubos"
            )
            return uci_engine_from_config(engine_config, engine_config["rating"])
        elif engine_type in NNUE_PRESETS:
            engine_config = next(
                engine for engine in load_config(str(Path(__file__).parent / "config/benchmark.yaml"))["engines"]
                if engine["player_id"] == engine_type
            )
            return nnue_engine_from_config(engine_config, engine_config["rating"])
        elif engine_type in LEELA_PRESETS:
            engine_config = next(
                engine for engine in load_config(str(Path(__file__).parent / "config/benchmark.yaml"))["engines"]
                if engine["player_id"] == engine_type
            )
            return leela_engine_from_config(engine_config, engine_config["rating"])
        elif engine_type == "survival":
            book_path = Path(__file__).parent / "data" / "openings" / "gm2001.bin"
            return SurvivalEngine(
                player_id="survival-bot",
                rating=1200,
                stockfish_path=args.stockfish_path,
                opening_book_path=str(book_path) if book_path.exists() else None,
                base_depth=12,
                blunder_threshold=3.0,
            )
        else:
            return StockfishEngine(
                player_id="stockfish-test",
                rating=1500,
                engine_path=args.stockfish_path,
                skill_level=args.stockfish_skill,
            )

    # Look up api flag from benchmark.yaml (e.g. "completion" for text-completion models)
    _llm_api_by_model: dict = {}
    _llm_configs_by_player: dict = {}
    _llm_configs_by_model: dict = {}
    try:
        import yaml as _yaml
        _cfg_path = Path(__file__).parent / "config" / "benchmark.yaml"
        if _cfg_path.exists():
            with open(_cfg_path) as _f:
                _cfg = _yaml.safe_load(_f) or {}
            # Subscription-only web models are available for explicitly
            # requested manual matches without adding them to scheduling.
            _manual_models = list(_cfg.get("llms", []) or [])
            _manual_models.extend(
                {**entry, "api": entry["web_api"]}
                for entry in _cfg.get("web_play_models", []) or []
                if entry.get("web_api") == "claude_code"
            )
            for _entry in _manual_models:
                _llm_configs_by_player[_entry.get("player_id")] = _entry
                _mn = _entry.get("model_name")
                if _mn:
                    _llm_configs_by_model[_mn] = _entry
                _api = _entry.get("api")
                if _mn and _api:
                    _llm_api_by_model[_mn] = _api
    except Exception:
        pass

    def manual_effort(model_name, reasoning_effort):
        """Resolve a subscription model's default before assigning its identity."""
        model_config = _llm_configs_by_model.get(model_name, {})
        if model_config.get("api") == "claude_code":
            return reasoning_effort or model_config.get("web_default_reasoning_effort", "high")
        return reasoning_effort

    for side in ("white", "black"):
        if getattr(args, f"{side}_engine"):
            continue
        model_name = getattr(args, f"{side}_model")
        model_config = _llm_configs_by_model.get(model_name, {})
        if model_config.get("api") == "claude_code":
            effort = manual_effort(model_name, getattr(args, f"{side}_reasoning_effort"))
            if (getattr(args, f"{side}_reasoning") is False
                    or getattr(args, f"{side}_reasoning_max_tokens") is not None
                    or effort not in model_config.get("web_reasoning_efforts", ["low", "medium", "high"])):
                print("Error: Claude Code models require a supported reasoning effort; no-reasoning and token budgets are unavailable")
                return 1

    def manual_player_id(
        model_name,
        reasoning=None,
        reasoning_effort=None,
        reasoning_max_tokens=None,
        custom_name=None,
    ):
        """Resolve the exact persisted player ID without starting a client."""
        if custom_name:
            return custom_name
        model_config = _llm_configs_by_model.get(model_name, {})
        base_id = (model_config["player_id"] if model_config.get("api") == "claude_code"
                   else model_name.split("/")[-1])
        player_id = resolve_player_id(base_id, manual_effort(model_name, reasoning_effort))
        if (
            not reasoning_effort
            and not reasoning_max_tokens
            and reasoning is False
            and "(no thinking)" not in player_id.lower()
        ):
            player_id = f"{player_id} (no thinking)"
        return player_id

    # Helper to create LLM player
    def create_llm(model_name, reasoning=None, reasoning_effort=None, reasoning_max_tokens=None, custom_name=None):
        player_id = manual_player_id(
            model_name,
            reasoning,
            reasoning_effort,
            reasoning_max_tokens,
            custom_name,
        )
        player_config = _llm_configs_by_player.get(
            player_id, _llm_configs_by_model.get(model_name, {}),
        )
        selected_backend = api_backend
        if api_backend == "openrouter" and _llm_api_by_model.get(model_name) in {"codex", "completion", "gemini", "claude_code"}:
            selected_backend = _llm_api_by_model.get(model_name, api_backend)
        if selected_backend == "claude_code":
            return ClaudeCodePlayer(
                player_id=player_id,
                model_name=player_config.get("web_model_name", model_name),
                reasoning_effort=manual_effort(model_name, reasoning_effort),
                timeout=player_config.get("timeout", 600),
            )
        if selected_backend == "gemini":
            gemini_model = model_name.removeprefix("google/")
            return GeminiPlayer(
                player_id=player_id,
                model_name=gemini_model,
                api_key=api_key if api_backend == "gemini" else os.environ.get("GEMINI_API_KEY"),
                reasoning=reasoning,
                reasoning_effort=reasoning_effort,
                timeout=player_config.get("timeout", 300),
            )
        if selected_backend == "codex":
            return CodexSubagentPlayer(
                player_id=player_id,
                model_name=model_name,
                reasoning_effort=reasoning_effort or "medium",
            )
        if _llm_api_by_model.get(model_name) == "completion":
            return OpenRouterCompletionPlayer(
                player_id=player_id,
                model_name=model_name,
                api_key=api_key,
            )
        return OpenRouterPlayer(
            player_id=player_id,
            model_name=model_name,
            api_key=api_key,
            max_tokens=args.max_tokens,
            reasoning=reasoning,
            reasoning_effort=reasoning_effort,
            reasoning_max_tokens=reasoning_max_tokens,
            provider_order=player_config.get("provider_order"),
            provider_ignore=player_config.get("provider_ignore"),
            timeout=player_config.get("timeout", 300),
        )

    # Track results across games
    results_summary = {"white": 0, "black": 0, "draw": 0}
    total_illegal_white = 0
    total_illegal_black = 0
    api_error_count = 0
    # Always retain a local retry source before any production write. Explicit
    # local experiments must stay local even when Firebase credentials exist.
    pgn_logger = PGNLogger(use_firestore=False) if args.save else None
    from rating.prompt_context import rating_snapshot
    manual_rating_store = RatingStore(path="data/ratings.json")
    if args.save and not getattr(args, "local_only", False):
        from game.publication import load_production_ratings
        try:
            await asyncio.to_thread(load_production_ratings, manual_rating_store)
        except Exception as error:
            print(f"Error: cannot load production game history; game not started: {error}")
            return 1

    if pgn_logger:
        from position_benchmark.stability_cap_shadow import (
            ensure_shadow_lock_before_saved_game,
            record_nonprospective_exclusion,
        )

        llm_player_ids = []
        if not args.white_engine:
            llm_player_ids.append(
                manual_player_id(
                    args.white_model,
                    args.white_reasoning,
                    args.white_reasoning_effort,
                    args.white_reasoning_max_tokens,
                    args.white_name,
                )
            )
        if not args.black_engine:
            llm_player_ids.append(
                manual_player_id(
                    args.black_model,
                    args.black_reasoning,
                    args.black_reasoning_effort,
                    args.black_reasoning_max_tokens,
                    args.black_name,
                )
            )
        llm_player_ids = list(dict.fromkeys(llm_player_ids))

        historical_counts = defaultdict(int)
        for result in pgn_logger.load_all_results():
            historical_counts[result.white_id] += 1
            historical_counts[result.black_id] += 1

        if getattr(args, "allow_nonprospective_save", False):
            for player_id in llm_player_ids:
                try:
                    exclusion = record_nonprospective_exclusion(
                        player_id,
                        reason=(
                            "explicit --allow-nonprospective-save before a "
                            "saved manual game"
                        ),
                    )
                except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
                    print(
                        f"Error: could not persist prospective opt-out for "
                        f"{player_id}: {error}"
                    )
                    return 1
                if exclusion:
                    print(
                        f"Prospective cap holdout disabled for {player_id} by "
                        "explicit saved-manual-game opt-out."
                    )
                else:
                    print(
                        f"Stability-cap prediction for {player_id} was already "
                        "locked; the manual opt-out does not alter it."
                    )
        else:
            for player_id in llm_player_ids:
                rating = manual_rating_store.get(player_id)
                game_snapshot = {
                    "games_played": max(
                        int(getattr(rating, "games_played", 0) or 0),
                        historical_counts[player_id],
                    ),
                    "games_rd": float(
                        getattr(rating, "games_rd", 350.0) or 350.0
                    ),
                    "rating_deviation": float(
                        getattr(rating, "rating_deviation", 350.0) or 350.0
                    ),
                }
                decision = ensure_shadow_lock_before_saved_game(
                    player_id,
                    game_snapshot=game_snapshot,
                    use_firestore=not getattr(args, "local_only", False),
                )
                if not decision.allowed:
                    print(
                        f"Error: saved manual game blocked for {player_id}; "
                        f"stability-cap shadow lock failed: {decision.message}"
                    )
                    print(
                        "Run the automatic position suite first, use --no-save, "
                        "or intentionally exclude this configuration with "
                        "--allow-nonprospective-save."
                    )
                    return 1
                if decision.record is not None and decision.message.startswith(
                    "immutable shadow prediction locked"
                ):
                    print(
                        f"Locked stability-cap shadow for {player_id}: "
                        f"{decision.status} (production effect: none)"
                    )

    try:
        for game_num in range(args.games):
            # Alternate colors if playing multiple games
            swap_colors = (game_num % 2 == 1) and args.games > 1

            # Determine engine types (with per-side overrides)
            white_engine_type = args.white_engine_type or args.engine_type
            black_engine_type = args.black_engine_type or args.engine_type

            # Create players for this game
            if swap_colors:
                # Swapped: original black config plays white, original white config plays black
                if args.black_engine:
                    white = create_engine(black_engine_type)
                else:
                    white = create_llm(args.black_model, reasoning=args.black_reasoning, reasoning_effort=args.black_reasoning_effort, reasoning_max_tokens=args.black_reasoning_max_tokens, custom_name=args.black_name)

                if args.white_engine:
                    black = create_engine(white_engine_type)
                else:
                    black = create_llm(args.white_model, reasoning=args.white_reasoning, reasoning_effort=args.white_reasoning_effort, reasoning_max_tokens=args.white_reasoning_max_tokens, custom_name=args.white_name)
            else:
                # Normal: original assignments
                if args.white_engine:
                    white = create_engine(white_engine_type)
                else:
                    white = create_llm(args.white_model, reasoning=args.white_reasoning, reasoning_effort=args.white_reasoning_effort, reasoning_max_tokens=args.white_reasoning_max_tokens, custom_name=args.white_name)

                if args.black_engine:
                    black = create_engine(black_engine_type)
                else:
                    black = create_llm(args.black_model, reasoning=args.black_reasoning, reasoning_effort=args.black_reasoning_effort, reasoning_max_tokens=args.black_reasoning_max_tokens, custom_name=args.black_name)

            if args.games > 1:
                print(f"\n{'='*50}")
                print(f"Game {game_num + 1}/{args.games}: {white.player_id} vs {black.player_id}")
                print("=" * 50)
            else:
                print(f"Manual game: {white.player_id} vs {black.player_id}")
            print()

            # Only apply pre-moves to the first game
            pre_moves = args.moves.split() if args.moves else None

            runner = GameRunner(
                white=white,
                black=black,
                max_moves=args.max_moves,
                verbose=True,
                pre_moves=pre_moves if game_num == 0 else None,
                checkpoint_dir=Path("data/checkpoints") if args.save else None,
                resume_checkpoint=resume_checkpoint,
                publish_live=bool(args.save and not getattr(args, "local_only", False)),
                rating_snapshots={
                    player.player_id: rating_snapshot(manual_rating_store, player.player_id)
                    for player in (white, black)
                },
            )

            try:
                result, pgn_str = await runner.play_game()

                print()
                print("-" * 50)
                print(f"White: {white.player_id}")
                print(f"Black: {black.player_id}")
                print(f"Result: {result.winner} ({result.termination})")
                print(f"Moves: {result.moves}")
                print(f"Illegal moves - White: {result.illegal_moves_white}, Black: {result.illegal_moves_black}")

                # Don't count or save games that ended due to API errors
                from game.publication import COMPLETED_TERMINATIONS
                if result.termination not in COMPLETED_TERMINATIONS:
                    print("Incomplete/error game - not saved or counted")
                    api_error_count += 1
                    continue

                # Track results
                results_summary[result.winner] += 1
                total_illegal_white += result.illegal_moves_white
                total_illegal_black += result.illegal_moves_black

                if args.games == 1:
                    print()
                    print("PGN:")
                    print(pgn_str)

                # Save if requested
                if pgn_logger:
                    saved_result = pgn_logger.save_game(result, pgn_str)
                    print(f"Saved to: {saved_result.pgn_path}")
                    if not getattr(args, "local_only", False):
                        from game.publication import publish_saved_game
                        result_path = pgn_logger.results_dir / f"{result.game_id}.json"
                        try:
                            receipt = await asyncio.to_thread(publish_saved_game, result_path)
                        except Exception as error:
                            print(f"Publication pending/failed: {error}")
                            print(f"Retry without replaying: python -m game.publication {result_path}")
                            return 1
                        print(f"Published and applied: {json.dumps(receipt)}")

            finally:
                # Close players after each game
                if hasattr(white, "close"):
                    if asyncio.iscoroutinefunction(white.close):
                        await white.close()
                    else:
                        white.close()
                if hasattr(black, "close"):
                    if asyncio.iscoroutinefunction(black.close):
                        await black.close()
                    else:
                        black.close()

        # Print summary if multiple games
        if args.games > 1:
            games_completed = sum(results_summary.values())
            print()
            print("=" * 50)
            print("SUMMARY")
            print("=" * 50)
            print(f"Games completed: {games_completed}/{args.games}")
            if api_error_count > 0:
                print(f"API errors: {api_error_count} (not saved)")
            print(f"White wins: {results_summary['white']}")
            print(f"Black wins: {results_summary['black']}")
            print(f"Draws: {results_summary['draw']}")
            print(f"Total illegal moves - White: {total_illegal_white}, Black: {total_illegal_black}")

        # Invalidate web cache if games were saved
        # The publisher invalidates production caches after applying ratings.

    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        if args.games > 1:
            games_completed = sum(results_summary.values())
            print(f"Games completed: {games_completed}/{args.games}")
            if api_error_count > 0:
                print(f"API errors: {api_error_count} (not saved)")
            print(f"White wins: {results_summary['white']}, Black wins: {results_summary['black']}, Draws: {results_summary['draw']}")

    return 0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Chess LLM Benchmark")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Run benchmark command
    run_parser = subparsers.add_parser("run", help="Run the benchmark")
    run_parser.add_argument(
        "--config", "-c",
        default="config/benchmark.yaml",
        help="Path to benchmark config file",
    )
    run_parser.add_argument(
        "--api-key",
        help="API key (OPENROUTER_API_KEY or GEMINI_API_KEY depending on --api)",
    )
    run_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose output",
    )
    run_parser.add_argument(
        "--max-cost",
        type=float,
        default=None,
        help="Maximum cost budget in dollars (default: $10, or from config)",
    )
    run_parser.add_argument(
        "--api",
        choices=["openrouter", "gemini", "codex"],
        default="openrouter",
        help="API backend to use (default: openrouter; codex runs only llms with api: codex)",
    )
    run_parser.add_argument(
        "--players",
        nargs="+",
        metavar="PLAYER_ID",
        help="Only schedule these LLM player_ids (e.g. \"gpt-6-astra (high)\"); "
             "they still play engine anchors and each other",
    )
    run_parser.add_argument(
        "--acquisition-plan",
        action="store_true",
        help="Print the freeze-, readiness-, budget-, and cost-aware acquisition plan without model calls",
    )

    # Leaderboard command
    lb_parser = subparsers.add_parser("leaderboard", help="Show leaderboard")
    lb_parser.add_argument(
        "--min-games",
        type=int,
        default=1,
        help="Minimum games to include",
    )
    lb_parser.add_argument(
        "--sort",
        choices=["rating", "legal", "cost"],
        default="rating",
        help="Sort by: rating (default), legal (legal move %%), cost ($/game)",
    )

    # Recalculate command
    recalc_parser = subparsers.add_parser("recalculate", help="Recalculate ratings from stored results")
    recalc_parser.add_argument(
        "--config", "-c",
        default="config/benchmark.yaml",
        help="Path to config file (for anchor definitions)",
    )
    recalc_parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show each game as it's processed",
    )
    recalc_parser.add_argument(
        "--validation-output",
        type=Path,
        help="Write an isolated local validation result instead of production ratings",
    )
    recalc_parser.add_argument(
        "--validation-seed-rd",
        type=float,
        help=f"Benchmark seed RD for --validation-output (production remains {BENCHMARK_SEED_RD:g})",
    )
    recalc_parser.add_argument(
        "--validation-disable-benchmark-seeds",
        action="store_true",
        help=(
            "Validation only: use ordinary legality/model-type initialization "
            "instead of position-benchmark seeds"
        ),
    )

    holdout_parser = subparsers.add_parser(
        "cap-holdout-status",
        help="Show prospective stability-cap holdout progress",
    )
    holdout_parser.add_argument(
        "--ratings",
        type=Path,
        help="Alternate game-only ratings target",
    )
    holdout_parser.add_argument(
        "--json",
        action="store_true",
        help="Print the complete current analysis as JSON",
    )

    # Manual game command
    manual_parser = subparsers.add_parser("manual", help="Run a manual game")
    manual_parser.add_argument(
        "--white-model",
        default="meta-llama/llama-4-maverick",
        help="White player model (OpenRouter)",
    )
    manual_parser.add_argument(
        "--black-model",
        default="deepseek/deepseek-chat-v3-0324",
        help="Black player model (OpenRouter)",
    )
    manual_parser.add_argument(
        "--white-engine",
        action="store_true",
        help="Use engine as white",
    )
    manual_parser.add_argument(
        "--black-engine",
        action="store_true",
        help="Use engine as black",
    )
    manual_parser.add_argument(
        "--engine-type",
        choices=ENGINE_PRESETS,
        default="stockfish",
        help="Default engine type (used if --white-engine-type or --black-engine-type not specified)",
    )
    manual_parser.add_argument(
        "--white-engine-type",
        choices=ENGINE_PRESETS,
        help="Engine type for white (overrides --engine-type)",
    )
    manual_parser.add_argument(
        "--black-engine-type",
        choices=ENGINE_PRESETS,
        help="Engine type for black (overrides --engine-type)",
    )
    manual_parser.add_argument(
        "--stockfish-skill",
        type=int,
        default=5,
        help="Stockfish skill level (0-20)",
    )
    manual_parser.add_argument(
        "--lc0-path",
        default="/opt/homebrew/bin/lc0",
        help="Path to lc0 executable",
    )
    manual_parser.add_argument(
        "--stockfish-path",
        default="stockfish",
        help="Path to stockfish executable (for survival engine)",
    )
    manual_parser.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        help="Max tokens for LLM response (0 = no limit, recommended for reasoning models)",
    )
    manual_parser.add_argument(
        "--white-reasoning-effort",
        choices=["minimal", "low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort level for white (minimal, low, medium, high, xhigh, max)",
    )
    manual_parser.add_argument(
        "--black-reasoning-effort",
        choices=["minimal", "low", "medium", "high", "xhigh", "max"],
        help="Reasoning effort level for black (minimal, low, medium, high, xhigh, max)",
    )
    manual_parser.add_argument(
        "--white-reasoning-max-tokens",
        type=int,
        help="Explicit thinking token budget for white (overrides effort)",
    )
    manual_parser.add_argument(
        "--black-reasoning-max-tokens",
        type=int,
        help="Explicit thinking token budget for black (overrides effort)",
    )
    white_reasoning_group = manual_parser.add_mutually_exclusive_group()
    white_reasoning_group.add_argument(
        "--white-reasoning",
        dest="white_reasoning",
        action="store_const",
        const=True,
        help="Enable reasoning mode for white LLM",
    )
    white_reasoning_group.add_argument(
        "--white-no-reasoning",
        dest="white_reasoning",
        action="store_const",
        const=False,
        help="Disable reasoning mode for white LLM",
    )
    manual_parser.set_defaults(white_reasoning=None)
    black_reasoning_group = manual_parser.add_mutually_exclusive_group()
    black_reasoning_group.add_argument(
        "--black-reasoning",
        dest="black_reasoning",
        action="store_const",
        const=True,
        help="Enable reasoning mode for black LLM",
    )
    black_reasoning_group.add_argument(
        "--black-no-reasoning",
        dest="black_reasoning",
        action="store_const",
        const=False,
        help="Disable reasoning mode for black LLM",
    )
    manual_parser.set_defaults(black_reasoning=None)
    manual_parser.add_argument(
        "--white-name",
        help="Custom display name for white LLM player",
    )
    manual_parser.add_argument(
        "--black-name",
        help="Custom display name for black LLM player",
    )
    manual_parser.add_argument(
        "--max-moves",
        type=int,
        default=200,
        help="Maximum moves per game",
    )
    manual_parser.add_argument(
        "--api-key",
        help="API key (OPENROUTER_API_KEY or GEMINI_API_KEY depending on --api)",
    )
    manual_parser.add_argument(
        "--no-save",
        action="store_false",
        dest="save",
        help="Don't save the game (saves by default)",
    )
    manual_parser.set_defaults(save=True)
    manual_parser.add_argument(
        "--local-only",
        action="store_true",
        help="Save locally without publishing or changing production ratings (default: publish and apply)",
    )
    manual_parser.add_argument(
        "--allow-nonprospective-save",
        action="store_true",
        help=(
            "Intentionally save without prospective cap enrollment and "
            "persistently exclude the LLM configuration(s) from that holdout"
        ),
    )
    manual_parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of games to play (alternates colors if > 1)",
    )
    manual_parser.add_argument(
        "--debug-engine",
        action="store_true",
        help="Enable debug logging for survival engine",
    )
    manual_parser.add_argument(
        "--api",
        choices=["openrouter", "gemini", "codex"],
        default="openrouter",
        help="API backend to use (default: openrouter)",
    )
    manual_parser.add_argument(
        "--moves",
        type=str,
        default=None,
        help="UCI moves to pre-play before starting (space-separated; cannot restore engine clocks)",
    )

    manual_parser.add_argument(
        "--resume-checkpoint",
        type=Path,
        help="Resume one saved game from its private checkpoint using the original matchup flags",
    )

    args = parser.parse_args()

    if args.command == "run":
        return asyncio.run(run_benchmark(args))
    elif args.command == "leaderboard":
        return asyncio.run(show_leaderboard(args))
    elif args.command == "recalculate":
        return asyncio.run(recalculate_ratings(args))
    elif args.command == "cap-holdout-status":
        return show_cap_holdout_status(args)
    elif args.command == "manual":
        return asyncio.run(run_manual_game(args))
    else:
        parser.print_help()
        return 0


if __name__ == "__main__":
    sys.exit(main())
