"""Artifact and report writers for external Stockfish benchmarks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final, cast

import yaml  # type: ignore[import-untyped]

from mcchess.eval.common import write_csv, write_json_atomic, write_text_atomic
from mcchess.eval.stockfish_types import SCOPE_NOTE, StockfishEvalConfig

GAME_CSV_FIELDS: Final[list[str]] = [
    "Game",
    "Stockfish level",
    "White",
    "Black",
    "Result",
    "Termination",
    "Winner",
    "Winner name",
    "McChess score",
    "Included in Elo",
]


def write_artifacts(
    *,
    output_dir: Path,
    config_path: Path,
    config: StockfishEvalConfig,
    result: dict[str, Any],
) -> Path:
    """Write config copy, JSON result, CSV table, and Markdown report."""

    write_text_atomic(
        output_dir / "config.yaml",
        yaml.safe_dump(asdict(config), sort_keys=False),
    )
    result_path = output_dir / "result.json"
    write_json_atomic(result_path, result)
    rows = game_summary_rows(cast(Sequence[Mapping[str, Any]], result.get("games", [])))
    write_csv(output_dir / "games.csv", GAME_CSV_FIELDS, rows)
    write_text_atomic(output_dir / "report.md", format_markdown_report(result))
    write_text_atomic(output_dir / "source_config_path.txt", str(config_path) + "\n")
    return result_path


def game_summary_rows(games: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Return display-friendly per-game rows for CSV and Markdown reports."""

    rows: list[dict[str, str]] = []
    for game in games:
        winner = game.get("winner")
        winner_name = game.get("winner_name")
        mcchess_score = game.get("mcchess_score")
        draw_label = "draw" if mcchess_score == 0.5 else ""
        included = (
            game.get("status") == "completed" and game.get("include_in_elo")
            and game.get("stockfish_elo") is not None and mcchess_score is not None
        )
        rows.append(
            {
                "Game": str(int(game["game_index"]) + 1),
                "Stockfish level": str(game["level"]),
                "White": str(game["white"]),
                "Black": str(game["black"]),
                "Result": str(game["result"]),
                "Termination": str(game.get("termination", "")),
                "Winner": str(winner if winner is not None else draw_label),
                "Winner name": str(winner_name if winner_name is not None else draw_label),
                "McChess score": "" if mcchess_score is None else f"{float(mcchess_score):.1f}",
                "Included in Elo": "yes" if included else "no",
            }
        )
    return rows


def format_markdown_report(result: Mapping[str, Any]) -> str:
    """Format a compact Markdown report for an external benchmark run."""

    run = _mapping(result.get("run"))
    summary = _mapping(result.get("summary"))
    protocol = _mapping(result.get("protocol"))
    metrics = _mapping(result.get("metrics"))
    elo = _mapping(metrics.get("elo_estimate", result.get("elo_estimate")))
    games = cast(Sequence[Mapping[str, Any]], result.get("games", []))
    rows = game_summary_rows(games)
    lines = [
        "# Stockfish External Benchmark Report",
        "",
        f"Run ID: `{run.get('id', result.get('run_id'))}`",
        "",
        f"Scope: {SCOPE_NOTE}",
        "",
        "## Summary",
        "",
        f"- Status: `{run.get('status', result.get('status'))}`",
        "- Games completed: "
        f"{summary.get('games_completed', result.get('games_completed'))} / "
        f"{summary.get('games_scheduled', result.get('num_games'))}",
        "- McChess W/D/L: "
        f"{summary.get('wins', result.get('wins'))} / "
        f"{summary.get('draws', result.get('draws'))} / "
        f"{summary.get('losses', result.get('losses'))}",
        f"- Rule draws: {summary.get('rule_draws', 'unavailable')}",
        f"- Move-cap draws: {summary.get('max_ply_draws', 'unavailable')}",
        f"- McChess score: {float(summary.get('score', result.get('score', 0.0))):.3f}",
        f"- Max ply: {protocol.get('max_ply', result.get('max_ply'))}",
        f"- Draw rule: `{protocol.get('draw_rule', result.get('draw_rule'))}`",
        f"- Color policy: `{protocol.get('color_policy', result.get('color_policy'))}`",
        f"- Opening protocol: `{protocol.get('opening_protocol', result.get('opening_protocol'))}`",
        f"- Stockfish search limit: `{_format_limit_summary(games)}`",
        "",
        "## Results by Stockfish Level",
        "",
        "| Level | Games | W | D | L | Rule draws | Move-cap draws | Score |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in summary.get("stockfish_levels", []):
        score = f"{level['score']:.1%}" if level["games_completed"] else "—"
        lines.append(
            f"| {level['name']} | {level['games_completed']}/{level['games_scheduled']} | "
            f"{level['wins']} | {level['draws']} | {level['losses']} | "
            f"{level['rule_draws']} | {level['max_ply_draws']} | {score} |"
        )
    lines.extend([
        "",
        "## Local Handicap Fit",
        "",
        f"- Games included: {elo.get('included_games', 'unavailable')}",
        "- Move-cap draws included at 0.5 points each: "
        f"{elo.get('included_max_ply_draws', 'unavailable')}",
        "- Fit and model interval are available in `result.json` under `metrics.elo_estimate`.",
        "",
        "## Game Table",
        "",
        "| " + " | ".join(GAME_CSV_FIELDS) + " |",
        "|---:|---|---|---|---|---|---|---|---:|---|",
    ])
    for row in rows:
        lines.append("| " + " | ".join(row[field] for field in GAME_CSV_FIELDS) + " |")
    lines.extend(
        [
            "",
            "## Interpretation Limits",
            "",
            "- Stockfish UCI_Elo is an engine handicap setting, not an online or official rating.",
            "- Interpret each level together with its recorded Stockfish limit, such as `time=1.0s/move`.",
            "- Stockfish 18 maps `UCI_Elo` to a skill setting fitted against the Stash engine. "
            "The benchmark uses those settings as configured. "
            "[Stockfish 18 source](https://github.com/official-stockfish/Stockfish/blob/sf_18/src/search.h)",
            "- The estimate is only meaningful for the exact checkpoint, MCTS budget, Stockfish binary, and config recorded in this run.",
            "- Do not use this report as training data or as evidence of Lichess/FIDE Elo.",
        ]
    )
    return "\n".join(lines) + "\n"


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _format_limit_summary(games: Sequence[Mapping[str, Any]]) -> str:
    limits: set[str] = set()
    for game in games:
        raw_limit = game.get("stockfish_limit")
        if not isinstance(raw_limit, Mapping):
            continue
        parts: list[str] = []
        if "time" in raw_limit:
            parts.append(f"time={raw_limit['time']}s/move")
        if "depth" in raw_limit:
            parts.append(f"depth={int(raw_limit['depth'])}")
        if "nodes" in raw_limit:
            parts.append(f"nodes={int(raw_limit['nodes'])}")
        if parts:
            limits.add(", ".join(parts))
    if not limits:
        return "not recorded"
    if len(limits) == 1:
        return next(iter(limits))
    return "; ".join(sorted(limits))
