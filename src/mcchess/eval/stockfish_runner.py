"""Match orchestration for external Stockfish benchmarks."""

from __future__ import annotations

import datetime as dt
import random
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any, Protocol

from mcchess.bots import Bot
from mcchess.eval.arena import BotConfig, build_bot
from mcchess.eval.schema import result_envelope
from mcchess.eval.stockfish_config import iter_scheduled_games, protocol_summary
from mcchess.eval.stockfish_game import play_stockfish_game
from mcchess.eval.stockfish_rating import estimate_mcchess_elo, insufficient_elo_estimate
from mcchess.eval.stockfish_types import (
    COLOR_POLICY,
    DRAW_RULE,
    SCOPE_NOTE,
    GameCallback,
    MoveCallback,
    StockfishEvalConfig,
    StockfishGameRecord,
)
from mcchess.eval.stockfish_utils import UciEngine


class BotBuilder(Protocol):
    def __call__(self, config: BotConfig, *, default_seed: int) -> Bot:
        """Build a configured bot."""


def run_stockfish_match(
    config: StockfishEvalConfig,
    engine: UciEngine,
    *,
    stockfish_id: Mapping[str, str] | None = None,
    stockfish_available_options: Sequence[str] | None = None,
    git_commit: str | None = None,
    config_path: str | None = None,
    move_callback: MoveCallback | None = None,
    game_callback: GameCallback | None = None,
    bot_builder: BotBuilder = build_bot,
) -> dict[str, Any]:
    """Run the configured external Stockfish benchmark."""

    random.seed(config.seed)
    started_at = dt.datetime.now(dt.timezone.utc).isoformat()
    start_time = time.perf_counter()
    agent = bot_builder(config.agent, default_seed=config.seed)
    games: list[StockfishGameRecord] = []
    illegal_moves = 0
    status = "completed"
    failure: dict[str, Any] | None = None

    for scheduled in iter_scheduled_games(config):
        game = play_stockfish_game(
            agent,
            engine,
            scheduled,
            max_ply=config.max_ply,
            move_delay_seconds=config.move_delay_seconds,
            move_callback=move_callback,
        )
        games.append(game)
        if game_callback is not None:
            game_callback(game)

        if game.status != "completed":
            status = "failed"
            illegal_moves += 1 if game.illegal_move is not None else 0
            failure = {
                "game_index": game.game_index,
                "level": game.level,
                "termination": game.termination,
                "illegal_move": game.illegal_move,
                "error": game.error,
            }
            break

    completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
    options_data = list(
        stockfish_available_options
        if stockfish_available_options is not None
        else sorted(str(name) for name in engine.options)
    )
    return result_envelope(
        run_id=config.run_id,
        run_type="stockfish_benchmark",
        status=status,
        seed=config.seed,
        started_at=started_at,
        completed_at=completed_at,
        elapsed_seconds=time.perf_counter() - start_time,
        git_commit=git_commit,
        config_path=config_path,
        config=asdict(config),
        protocol=protocol_summary(config),
        participants={
            "mcchess": {
                "name": agent.name,
                "checkpoint_path": config.agent.checkpoint_path,
            },
            "stockfish": {
                "path": config.stockfish_path,
                "id": dict(stockfish_id or engine.id),
                "available_options": options_data,
            },
        },
        summary={
            "games_scheduled": config.num_games,
            **_score_summary(games),
            "stockfish_levels": _level_summaries(config, games),
            "illegal_moves": illegal_moves,
            "failure": failure,
        },
        metrics={"elo_estimate": asdict(estimate_mcchess_elo(games))},
        games=[asdict(game) for game in games],
    )


def setup_failure_result(
    config: StockfishEvalConfig,
    *,
    config_path: str,
    git_commit: str | None,
    started_at: str,
    elapsed_seconds: float,
    error: Exception,
) -> dict[str, Any]:
    """Build a failed result for setup failures before any game starts."""

    completed_at = dt.datetime.now(dt.timezone.utc).isoformat()
    failure = {
        "stage": "setup",
        "error": f"{type(error).__name__}: {error}",
    }
    return result_envelope(
        run_id=config.run_id,
        run_type="stockfish_benchmark",
        status="failed",
        seed=config.seed,
        started_at=started_at,
        completed_at=completed_at,
        elapsed_seconds=elapsed_seconds,
        git_commit=git_commit,
        config_path=config_path,
        config=asdict(config),
        protocol=protocol_summary(config),
        participants={
            "mcchess": {
                "name": config.agent.name,
                "checkpoint_path": config.agent.checkpoint_path,
            },
            "stockfish": {
                "path": config.stockfish_path,
                "id": None,
                "available_options": [],
            },
        },
        summary={
            "games_scheduled": config.num_games,
            **_score_summary([]),
            "stockfish_levels": _level_summaries(config, []),
            "illegal_moves": 0,
            "failure": failure,
        },
        metrics={"elo_estimate": asdict(insufficient_elo_estimate())},
        games=[],
    )


def _score_summary(games: Sequence[StockfishGameRecord]) -> dict[str, int | float]:
    scores: Counter[float] = Counter()
    max_ply_draws = 0
    for game in games:
        if game.status != "completed":
            continue
        if game.mcchess_score not in (0.0, 0.5, 1.0):
            raise RuntimeError("completed game has no valid McChess score")
        scores[game.mcchess_score] += 1
        max_ply_draws += int(game.mcchess_score == 0.5 and game.termination == "max_ply")

    completed = scores.total()
    return {
        "games_completed": completed,
        "wins": scores[1.0],
        "draws": scores[0.5],
        "rule_draws": scores[0.5] - max_ply_draws,
        "max_ply_draws": max_ply_draws,
        "losses": scores[0.0],
        "score": (scores[1.0] + 0.5 * scores[0.5]) / completed if completed else 0.0,
    }


def _level_summaries(
    config: StockfishEvalConfig, games: Sequence[StockfishGameRecord],
) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    start = 0
    for level in config.stockfish_levels:
        end = start + level.games
        summaries.append({
            "name": level.name,
            "stockfish_elo": level.stockfish_elo,
            "games_scheduled": level.games,
            **_score_summary(games[start:end]),
        })
        start = end
    return summaries


__all__ = [
    "COLOR_POLICY",
    "DRAW_RULE",
    "SCOPE_NOTE",
    "run_stockfish_match",
    "setup_failure_result",
]
