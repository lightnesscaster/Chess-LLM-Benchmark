# Chess LLM Benchmark

This benchmark evaluates LLM chess-playing ability by having models play games against calibrated engine anchors and other LLMs. Leaderboard Elo ratings are fitted jointly to all rated games, calibrated to approximate Lichess Classical ratings.

Results can be seen [here](https://chessbenchllm.onrender.com/)

Author can be contacted at dfj2106@columbia.edu

## How It Works

**Gameplay** LLMs receive the current position (FEN + ASCII board) and return a single UCI move or exactly `resign`. In model-versus-model games and human challenges they may attach `offer_draw` to a legal move, or respond to a pending opponent offer with `accept_draw`. Resignation is optional, is based only on the model's own assessment, and counts as a normal loss. The first illegal move in a game gets one retry with a warning; the player's second illegal response anywhere in that game is a forfeit, including a failed same-turn retry.

Draw offers accompany a move, for example `e2e4 offer_draw`. The opponent can accept with exactly `accept_draw` or decline by playing a legal move. An illegal retry preserves the pending offer; an offer attached to an illegal move is not created. Accepted offers end the game as `draw_agreement`, count as rated draws, and are annotated in the saved PGN. Engine opponents do not negotiate offers. Position-only probes keep their existing move-only protocol.

In **Play an LLM**, select “Offer a draw with my next move” before moving, or use the accept/decline controls when the model offers. Live model matches show pending offers beside the board. These rules apply to newly started CLI games; already-running CLI processes retain their loaded rules.

**Anchor Engines** Games are played against engines with known Lichess Classical in order to anchor our rating pool to the Lichess Classical pool. Engines reproduce their lichess bot's classical conditions; see the [eubos anchor calibration](docs/anchor_calibration/2026-09-30-eubos/README.md).

**Rating Calculation** The leaderboard fits color-neutral Elo ratings and a shared White advantage to game outcomes. FIDE rating is estimated using [ChessGoals.com FIDE conversion data](https://chessgoals.com/rating-comparison/).

More general methodology notes are [on the website](https://chessbenchllm.onrender.com/methodology).

The position benchmark measures 50 core positions for each model configuration.
Its acquisition policy can defer the 48 game-like positions and eight continuation
probes when a fully measured lower effort passes the downside screen. A full
audit fills all missing panels. [Run and verify a production position benchmark](position_benchmark/README.md#run-a-production-position-benchmark).

## Installation

```bash
pip install -r requirements.txt
```

Using anchor engines requires installing them individually. [Maia](https://maiachess.com) [Eubos](https://github.com/cjbolt/EubosChess)

The `stockfish-nnue-pure` and `stockfish-nnue-depth1` players (Stockfish 19's NNUE with no search, and with `go depth 1`) need a Stockfish 19 build with an added `nnuemoves` command: run `scripts/build_nnue_stockfish.sh`. They are rated like LLMs, not anchors. Engine-vs-engine manual games need no API key:

```bash
python cli.py manual --white-engine --black-engine --white-engine-type stockfish-nnue-pure --black-engine-type maia-1100 --games 10
```

The `leela-791556-policy` and `leela-791556-value` players are a Leela Chess Zero network (791556, bundled with lc0) with no search: `policy` plays the policy head's top move (what lc0 plays at one node), `value` plays the move whose resulting position the value head rates best. They need lc0's Python bindings and the network: run `scripts/install_leela.sh`. They are rated like LLMs, not anchors:

```bash
python cli.py manual --white-engine --black-engine --white-engine-type leela-791556-policy --black-engine-type maia-1900 --games 10
```

## Usage

### Set API Key

```bash
export OPENROUTER_API_KEY="your-key"
```

### Follow Live Games

Open `/live` on the web app to follow saved rated manual runs and scheduled
benchmark games. `/api/live-games` exposes only player IDs, board/move history,
status, timestamps, result, and illegal-move counts; it never includes model
prompts, raw responses, or private human-game fields. `--local-only`, `--no-save`,
and position/stability probes do not broadcast.

Snapshots use the `live_games` Firestore collection when Firebase is configured
(`FIREBASE_ENABLED`, `FIREBASE_CREDENTIALS_JSON`, `GOOGLE_APPLICATION_CREDENTIALS`,
or the repository's `firebase-key.json`). Configure the game runner and web app
for the same Firebase project to follow remote games. Without Firebase, snapshots
are atomic per-game JSON files in `data/live_games/` and are visible only to a web
app sharing that directory. Render authentication for completed-game publication
alone does not provide remote live snapshots; no per-move Render jobs are created.

Live publishing runs in a coalescing background writer with bounded RPC timeouts
and at most one second of final flushing. Storage failures do not change moves,
PGN, ratings, or completed-game publication. Heartbeats run every 15 seconds;
after 90 seconds without one, an active game is shown as interrupted. Active and
interrupted snapshots disappear after 30 minutes, and finished/error snapshots
after 10 minutes. The API uses `Cache-Control: no-store`, caches backend reads for
at most two seconds, and returns HTTP 503 during storage outages. Expiry is
filtered on reads; expired local files and Firestore documents remain in storage
until separate cleanup removes them.

### Run Manual Games

Saved manual games **automatically publish their replay and apply production ratings**
when they finish. This is part of the CLI, not a chat automation. The local result
is retained first; the production result and both rating updates are one idempotent
transaction, followed by participant freeze checks and cache invalidation.

This repository's publishing target is ChessBench on Render. Install and authenticate
the Render CLI before playing rated games, and register/seed both players in production.
Use `--local-only` to save an experiment without production writes, or `--no-save` for
a disposable test. Failed/incomplete games are not rated.

If publishing fails, the command exits nonzero and prints the retry command:
`python -m game.publication /absolute/path/to/result.json`.
The adjacent `.publication` receipt tracks the remote job, so retries wait for an
existing job or safely retry a failed one; they do not count the same game twice.
No web deployment is needed for this local CLI workflow: the publisher sends its
worker code to an authenticated Render job without exporting server credentials.

```bash
# LLM vs Stockfish (default engine)
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --stockfish-skill 5

# LLM vs LLM
python cli.py manual --white-model meta-llama/llama-4-maverick --black-model deepseek/deepseek-chat-v3-0324

# Multiple games (alternates colors each game)
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --games 10

# Against different engine types
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --engine-type maia-1100
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --engine-type random
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --engine-type eubos

# With reasoning models (use max-tokens 0 for extended thinking)
python cli.py manual --white-model deepseek/deepseek-r1 --black-engine --white-reasoning-effort high --max-tokens 0

# Enable reasoning mode for hybrid models
python cli.py manual --white-model deepseek/deepseek-chat --black-engine --reasoning

# Don't save the game
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --no-save
```

**Manual command engine presets:** `stockfish`, `maia-1100`, `maia-1900`, `random`, `eubos`, `survival`, `stockfish-nnue-pure`, `stockfish-nnue-depth1`, `leela-791556-policy`, `leela-791556-value`

> Note: `eubos` is a hardcoded preset. For custom UCI engines in benchmarks, use `type: uci` in config.

Saved manual and scheduled games write private, atomic checkpoints to
`data/checkpoints/<game-id>.json`. These preserve the moves, engine clocks,
selected time control and increment, speed scaling, retry counters, draw offers,
reported usage, and rating context. Resume an interrupted game with its original
matchup and settings plus the checkpoint path:

```bash
python cli.py manual --white-model meta-llama/llama-4-maverick --black-engine --engine-type eubos --resume-checkpoint data/checkpoints/<game-id>.json
```

Resume requires `--games 1` (the default) and cannot be combined with `--moves`
or `--no-save`. It keeps the game ID and uses the normal save/publication flow;
a completed checkpoint can be retried without replaying the game. `--local-only`
saved experiments also get checkpoints. `--no-save` runs do not create them.

Clocked engine searches checkpoint elapsed thinking every second. Resuming uses
the last durable remaining time without charging offline downtime or granting a
new increment. An in-flight model request may have unreported usage, which is
marked as partial on resume. Existing processes started before checkpoint support
cannot recover missing clocks. `--moves` remains available for LLM-only history
continuations, but cannot restore a clocked engine game.

### Run Full Benchmark

```bash
python cli.py run -c config/benchmark.yaml -v
```

### View Leaderboard

```bash
python cli.py leaderboard --min-games 5
python cli.py leaderboard --sort legal   # Sort by legal move %
python cli.py leaderboard --sort cost    # Sort by $/game
```

### Recalculate Ratings

Recalculate all ratings from stored game results (useful after playing manual games or changing anchor ratings):

```bash
python cli.py recalculate -c config/benchmark.yaml
```

### Web Interface

Available at [https://chessbenchllm.onrender.com](https://chessbenchllm.onrender.com)

```bash
python web/app.py
# Open http://localhost:5000
```

Features:
- **Leaderboard** with jointly fitted Elo ratings, FIDE estimates, confidence intervals, legal move rates, $/game, and release dates
- **Game library** with filtering by player and pagination
- **Interactive game viewer** with move-by-move navigation
- **Client-side Stockfish analysis** (toggle-able eval bar + top engine lines)
- **Timeline chart** showing rating progression over time
- **Cost vs Rating chart** with efficiency frontier
- **Methodology page** explaining the rating system
- **JSON API** at `/api/leaderboard`, `/api/games`, `/api/game/<id>`
- **Google login** for site accounts through Firebase Authentication
- **Admin play arena** for playing configured LLMs without affecting benchmark ratings

### Login and Admin Play Setup

The web app uses Firebase Authentication for Google sign-in. Any Google user
with a verified email can log in, but `/admin/play` and its APIs are restricted
to the comma-separated `ADMIN_EMAILS` allowlist. The Render blueprint designates
`johnstondaniel4@gmail.com` as the initial administrator.

1. In the Firebase console for the existing project, open **Authentication →
   Sign-in method** and enable **Google**.
2. Under **Authentication → Settings → Authorized domains**, add the production
   Render hostname (currently `chessbenchllm.onrender.com`). Firebase includes
   `localhost` for local development by default.
3. In **Project settings → General → Your apps**, create or select a Web app and
   copy its public `apiKey` value into `FIREBASE_WEB_API_KEY`.
4. Configure these environment variables in Render:

   - `FIREBASE_CREDENTIALS_JSON`: existing Firebase service-account JSON
   - `FIREBASE_WEB_API_KEY`: public API key from the Firebase Web app
   - `FLASK_SECRET_KEY`: long random value used to sign login/game sessions
   - `ADMIN_EMAILS`: comma-separated verified admin emails
   - `HUMAN_GAME_DISPLAY_ALIASES`: optional JSON object mapping account emails
     to public names in the game library, for example
     `{"player@example.com":"chess_handle"}`. This changes presentation and
     filtering only; saved Lichess identities and rating inputs stay unchanged.
   - `OPENROUTER_API_KEY`: enables configured OpenRouter and completion models
   - `GEMINI_API_KEY`: optional; enables entries configured with `api: gemini`
   - `CODEX_AUTH_JSON_B64`: base64-encoded Codex CLI `auth.json` used only by
     the admin play arena
   - `CLAUDE_CODE_OAUTH_TOKEN`: long-lived token from `claude setup-token`
     used only by the admin play arena

The Render service installs the official Codex and Claude Code CLIs during its
build. Codex credentials are seeded into the private `/var/data/codex` disk so
token refreshes survive deploys. Claude Code runs in print mode with tools,
plugins, browser access, and session persistence disabled. Subscription-backed
CLI models remain subject to the usage limits of their respective plans.
At startup, the service makes one minimal, tool-free request to each configured
Claude web opponent and writes an availability catalog. The admin dropdown
fails closed and lists only models that the deployed subscription successfully
accessed during that check.

Adding a model does not need a deploy. On Render, the arena reads
the `web_play_models` and `llms` sections of `config/benchmark.yaml` from `main`
on GitHub (cached for two minutes, falling back to the bundled copy), and Claude
models that appear after startup are verified in the background and listed once
the check passes. Set `LIVE_MODEL_CONFIG_URL` to override the source, or to an
empty value to use only the bundled config. Pricing (`config/pricing.json`) and
release metadata (`data/model_publish_dates.json`) also refresh from `main` every
two minutes. The leaderboard, cost estimates, charts, and model seeding use these
live records. A metadata change invalidates the leaderboard cache. Failed or
invalid downloads retain the last valid snapshot, with bundled files as the
initial fallback; local development and explicit alternate data files stay local.
Set `LIVE_PRICING_URL` or `LIVE_MODEL_PUBLISH_DATES_URL` to override either source,
or set either to an empty value to disable its live updates independently.

Model additions become available after committing and pushing the configuration,
pricing, and release metadata to `main`; local edits alone are not visible to the
site. Include `[skip render]`
in a model-only commit message to prevent Render from starting an automatic
deploy. Allow up to two minutes for the arena's model list to refresh. The
leaderboard separately requires at least one completed published rated game;
adding an arena opponent does not create a leaderboard result.

For local development, set the same variables and run `python web/app.py`.
The Firebase project ID and default auth domain are derived from the service
account; set `FIREBASE_PROJECT_ID` or `FIREBASE_AUTH_DOMAIN` only when an
override is needed.

Interactive human games live only in the administrator's signed browser session.
They are not saved as benchmark games and never update Glicko ratings.

## Configuration

Edit `config/benchmark.yaml` to configure:

- **LLM models** to benchmark (via OpenRouter)
- **Engine anchors** (Stockfish, Maia, Random, or any UCI engine)
- **Games per matchup** and concurrency settings

Example:
```yaml
benchmark:
  games_vs_anchor_per_color: 10
  games_vs_llm_per_color: 5
  max_concurrent: 4
  max_moves: 200
  rating_threshold: 600  # Only pair players within this rating difference

engines:
  - player_id: "random-bot"
    type: random
    rating: 400

  - player_id: "maia-1100"
    type: maia
    lc0_path: "/opt/homebrew/bin/lc0"
    weights_path: "maia-1100.pb.gz"
    rating: 1628

  - player_id: "eubos"
    type: uci                    # Generic UCI engine
    path: "/path/to/engine"
    rating: 2200
    initial_time: 900            # Clock-based time control (seconds)
    increment: 10

llms:
  - player_id: "llama-4-maverick"
    model_name: "meta-llama/llama-4-maverick"
    temperature: 0.0
    max_tokens: 10

  - player_id: "deepseek-r1"
    model_name: "deepseek/deepseek-r1"
    reasoning_effort: "medium"  # minimal, low, medium, high
```

**Engine types:** `stockfish`, `maia`, `random`, `uci` (generic UCI engine)

## Project Structure

```
├── cli.py                 # Main CLI entrypoint
├── config/
│   └── benchmark.yaml     # Benchmark configuration
├── engines/               # Chess engine wrappers
│   ├── base_engine.py     # Base engine class
│   ├── stockfish_engine.py
│   ├── maia_engine.py
│   ├── random_engine.py
│   └── uci_engine.py      # Generic UCI engine wrapper
├── llm/                   # LLM player clients
│   ├── base_llm.py        # Base LLM player class
│   ├── openrouter_client.py
│   └── prompts.py         # Chess prompt templates
├── game/                  # Game execution
│   ├── game_runner.py     # Core game loop
│   ├── match_scheduler.py # Parallel game execution
│   ├── models.py          # Pydantic data models
│   ├── pgn_logger.py      # PGN/result saving
│   └── stats_collector.py # Win/loss/draw stats
├── rating/                # Rating system
│   ├── glicko2.py         # Glicko-2 implementation
│   ├── rating_store.py    # Local JSON storage
│   ├── leaderboard.py     # Leaderboard formatting
│   ├── fide_estimate.py   # FIDE rating estimation
│   └── cost_calculator.py # API cost calculation
├── position_benchmark/     # Position-based rating predictor and canonical spec
│   ├── README.md          # Production methodology and frozen validation record
│   ├── benchmark_manifest.json # Active panel/result registry
│   ├── panels/            # Required core and explicitly optional position sets
│   ├── results/           # Results separated by panel
│   ├── candidates/        # Non-production source pools
│   ├── legacy/            # Archived mixed/index-based artifacts
│   ├── run_benchmark.py   # History-replayed position runner
│   └── predictions.py     # Readiness rules, formula, and downside caps
├── web/                   # Web interface
│   ├── app.py             # Flask application
│   ├── timeline_chart.py  # Rating timeline visualization
│   ├── cost_chart.py      # Cost vs rating visualization
│   ├── templates/         # HTML templates
│   └── static/            # CSS/JS assets
└── data/                  # Output (gitignored)
    ├── games/             # PGN files
    ├── results/           # JSON game results
    ├── ratings.json       # Current ratings
    ├── lichess_to_fide.json      # FIDE conversion data
    └── model_publish_dates.json  # Model release dates
```

## Rating System

The web leaderboard, its JSON API, and `cli.py leaderboard` use a regularized Bradley–Terry fit over saved rated games. The fit estimates a color-neutral Elo for each player and one shared White advantage. RD is the approximate posterior standard deviation. Position benchmark means provide priors for measured players.

The game scheduler and per-game publication receipts continue to use incremental Glicko-2 ratings. The public leaderboard refits from the published results on cache refresh.

Engine anchors have fixed ratings based on their approximate Elo and are never updated.


## Illegal Move Policy

- First illegal move: Warning sent, LLM gets one retry
- Second illegal move: Immediate forfeit (loss), following FIDE rules

The retry prompt tells the LLM which move was illegal but does not provide a list of legal moves.
