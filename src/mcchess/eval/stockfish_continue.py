"""Continue the prematurely stopped games in the published October benchmark."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import platform
import time
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import chess.engine
import torch

from mcchess.eval.arena import build_bot
from mcchess.eval.common import DRAW_RULE, git_commit, write_json_atomic
from mcchess.eval.keep_awake import keep_system_awake
from mcchess.eval.stockfish_config import iter_scheduled_games, load_config
from mcchess.eval.stockfish_game import play_stockfish_game, replay_moves
from mcchess.eval.stockfish_types import ScheduledStockfishGame, StockfishEvalConfig
from mcchess.eval.stockfish_utils import resolve_stockfish_path

CLAIM_TERMINATIONS = {"threefold_repetition", "fifty_moves"}
WORKER_COUNT = 2


def _sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _load_source() -> tuple[dict[str, Any], StockfishEvalConfig, dict[str, Any]]:
    manifest = json.loads(Path("models_archive/manifest.json").read_text(encoding="utf-8"))
    entry = manifest["evaluation"]["external_stockfish_wide_benchmark"]
    source_path = Path(entry["result_path"])
    raw = source_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["result_sha256"]:
        raise ValueError("published benchmark checksum does not match")
    source = json.loads(raw)
    config_path = Path(entry["config_path"])
    config = load_config(config_path)
    # Use the archived settings as the reference, excluding local run destinations.
    config_data = json.loads(json.dumps(asdict(config)))
    path_fields = {"run_id", "output_dir", "stockfish_path"}
    if {k: v for k, v in config_data.items() if k not in path_fields} != {
        k: v for k, v in source["config"].items() if k not in path_fields
    }:
        raise ValueError("benchmark config differs from the archived settings")
    provenance = {
        "draw_rule": DRAW_RULE,
        "source_path": str(source_path),
        "source_sha256": entry["result_sha256"],
        "config_path": str(config_path),
        "config": config_data,
        "checkpoint_sha256": manifest["artifact"]["sha256"],
        "stockfish_sha256": source["provenance"]["stockfish_sha256"],
        "git_commit": git_commit(),
        "fresh_stockfish_per_game": True,
    }
    return source, config, provenance


def _continuations(
    source: dict[str, Any], config: StockfishEvalConfig
) -> list[tuple[ScheduledStockfishGame, dict[str, Any]]]:
    games = []
    for scheduled, game in zip(iter_scheduled_games(config), source["games"], strict=True):
        if game["termination"] not in CLAIM_TERMINATIONS:
            continue
        moves = game["moves"]
        board = replay_moves(scheduled.starting_fen, moves)
        old_outcome = board.outcome(claim_draw=True)
        if (
            game["game_index"] != scheduled.game_index
            or game["starting_fen"] != scheduled.starting_fen
            or game["level"] != scheduled.level.name
            or game["mcchess_color"] != ("white" if scheduled.mcchess_color else "black")
            or game["stockfish_options"] != scheduled.level.options
            or game["stockfish_limit"] != scheduled.level.limit
            or len(moves) != game["ply_count"]
            or len(moves) >= config.max_ply
            or board.fen() != game["final_fen"]
            or board.outcome(claim_draw=False) is not None
            or old_outcome is None
            or old_outcome.termination.name.lower() != game["termination"]
            or game["mcchess_score"] != 0.5
        ):
            raise ValueError(f"invalid continuation source for game {scheduled.game_index}")
        games.append((scheduled, game))
    return games


def _result_path(output_dir: Path, game_index: int) -> Path:
    return output_dir / "games" / f"{game_index:03d}.json"


def _read_completed(
    path: Path,
    original: dict[str, Any],
    max_ply: int,
    provenance: dict[str, Any],
) -> dict[str, Any]:
    attempt = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(attempt, dict) or attempt.get("provenance") != provenance:
        raise ValueError(f"{path} belongs to a different run")
    record = attempt["game"]
    prefix = original["moves"]
    moves = record["moves"]
    if (
        record["status"] != "completed"
        or any(record[key] != original[key] for key in (
            "game_index", "starting_fen", "level", "mcchess_color",
            "stockfish_options", "stockfish_limit",
        ))
        or not len(prefix) < len(moves) <= max_ply
        or moves[:len(prefix)] != prefix
        or attempt["continued_moves"] != moves[len(prefix):]
        or attempt["resumed_from_ply"] != len(prefix)
    ):
        raise ValueError(f"invalid completed continuation: {path}")
    board = replay_moves(record["starting_fen"], moves)
    outcome = board.outcome(claim_draw=False)
    termination = outcome.termination.name.lower() if outcome else "max_ply"
    result = outcome.result() if outcome else "1/2-1/2"
    winner = None
    if outcome is not None and outcome.winner is not None:
        winner = "white" if outcome.winner else "black"
    score = 0.5 if winner is None else float(winner == record["mcchess_color"])
    if (
        len(moves) != record["ply_count"]
        or board.fen() != record["final_fen"]
        or record["termination"] != termination
        or record["result"] != result
        or record["mcchess_score"] != score
        or (outcome is None and len(moves) != max_ply)
    ):
        raise ValueError(f"continuation replay disagrees with {path}")
    return attempt


def _run_worker(
    args: argparse.Namespace,
    config: StockfishEvalConfig,
    provenance: dict[str, Any],
    games: list[tuple[ScheduledStockfishGame, dict[str, Any]]],
) -> int:
    pending = []
    output_dir: Path = args.output_dir
    for scheduled, original in games[args.worker::WORKER_COUNT]:
        path = _result_path(output_dir, scheduled.game_index)
        if path.is_file():
            _read_completed(path, original, config.max_ply, provenance)
        else:
            pending.append((scheduled, original, path))
    if not pending:
        return 0

    engine_path = resolve_stockfish_path(config.stockfish_path, args.stockfish_path)
    assert config.agent.checkpoint_path is not None
    for path, key in (
        (Path(engine_path), "stockfish_sha256"),
        (Path(config.agent.checkpoint_path), "checkpoint_sha256"),
    ):
        if _sha256(path) != provenance[key]:
            raise ValueError(f"{key} mismatch for {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("the published benchmark uses CUDA")
    agent = build_bot(replace(config.agent, device="cuda"), default_seed=config.seed)
    hardware = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "python_chess": chess.__version__,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": "cuda",
        "worker": args.worker,
    }
    failures = 0
    for scheduled, original, path in pending:
        started_at = dt.datetime.now(dt.timezone.utc)
        clock = time.perf_counter()
        prefix = original["moves"]
        attempt: dict[str, Any] = {
            "provenance": provenance,
            "hardware": hardware,
            "started_at": started_at.isoformat(),
            "game_index": scheduled.game_index,
            "resumed_from_ply": len(prefix),
            "original_termination": original["termination"],
        }
        try:
            with chess.engine.SimpleEngine.popen_uci(engine_path) as engine:
                attempt["stockfish"] = dict(engine.id)
                record = play_stockfish_game(
                    agent, engine, scheduled, max_ply=config.max_ply, played_moves=prefix,
                )
                engine.quit()
            attempt["game"] = asdict(record)
            attempt["continued_moves"] = record.moves[len(prefix):]
            completed = record.status == "completed"
        except (OSError, RuntimeError, ValueError, chess.engine.EngineError) as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
            completed = False
        attempt["status"] = "completed" if completed else "failed"
        attempt["elapsed_seconds"] = time.perf_counter() - clock
        attempt["completed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
        if completed:
            destination = path
        else:
            failures += 1
            destination = output_dir / "failed" / f"{path.stem}-{time.time_ns()}.json"
        write_json_atomic(destination, attempt)
        print(f"game {scheduled.game_index}: {attempt['status']} ({destination})", flush=True)
    return int(failures > 0)


def _write_report(
    output_dir: Path,
    source: dict[str, Any],
    config: StockfishEvalConfig,
    provenance: dict[str, Any],
    games: list[tuple[ScheduledStockfishGame, dict[str, Any]]],
) -> int:
    levels: dict[int, Counter[str]] = {}
    attempts = []
    for scheduled, original in games:
        path = _result_path(output_dir, scheduled.game_index)
        if not path.is_file():
            continue
        attempt = _read_completed(path, original, config.max_ply, provenance)
        attempts.append(attempt)
        record = attempt["game"]
        counts = levels.setdefault(original["stockfish_elo"], Counter())
        counts[{1.0: "wins", 0.5: "draws", 0.0: "losses"}[record["mcchess_score"]]] += 1
        counts["max_ply_draws"] += record["termination"] == "max_ply"

    complete = len(attempts) == len(games)
    historical_points = sum(game["mcchess_score"] for game in source["games"])
    points = sum(item["game"]["mcchess_score"] for item in attempts)
    elapsed = None
    if attempts:
        first = min(dt.datetime.fromisoformat(item["started_at"]) for item in attempts)
        last = max(dt.datetime.fromisoformat(item["completed_at"]) for item in attempts)
        elapsed = (last - first).total_seconds()
    report = {
        "status": "completed" if complete else "incomplete",
        "provenance": provenance,
        "games_scheduled": len(games),
        "games_completed": len(attempts),
        "historical_games": len(source["games"]),
        "historical_score": historical_points / len(source["games"]),
        "fixed_prefix_score": (
            (historical_points - len(games) * 0.5 + points) / len(source["games"])
            if complete else None
        ),
        "continued_plies": sum(len(item["continued_moves"]) for item in attempts),
        "wall_span_seconds": elapsed,
        "levels": {
            str(elo): {key: counts[key] for key in ("wins", "draws", "losses", "max_ply_draws")}
            for elo, counts in sorted(levels.items())
        },
        "scope": "Fixed-prefix continuation of archived games with a fresh Stockfish engine.",
    }
    write_json_atomic(output_dir / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return int(not complete)


def main() -> int:
    """Run one of two disjoint workers or aggregate their verified results."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--worker", type=int, choices=range(WORKER_COUNT))
    mode.add_argument("--report", action="store_true")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--stockfish-path")
    parser.add_argument("--keep-awake", action="store_true")
    args = parser.parse_args()

    source, config, provenance = _load_source()
    games = _continuations(source, config)
    if args.report:
        return _write_report(args.output_dir, source, config, provenance, games)
    with keep_system_awake(enabled=args.keep_awake):
        return _run_worker(args, config, provenance, games)


if __name__ == "__main__":
    raise SystemExit(main())
