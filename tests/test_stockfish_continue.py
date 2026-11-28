from __future__ import annotations

from pathlib import Path

import pytest

from mcchess.eval.stockfish_continue import (
    _continuations,
    _load_source,
    _read_completed,
    _result_path,
    _write_report,
)


def test_october_continuation_selects_only_the_premature_draws(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    source, config, provenance = _load_source()
    games = _continuations(source, config)

    assert len(games) == 38
    assert sum(game["ply_count"] for _, game in games) == 4462
    assert len({item.game_index for item, _ in games}) == len(games)
    assert _write_report(tmp_path, source, config, provenance, games) == 1
    assert '"fixed_prefix_score": null' in (tmp_path / "summary.json").read_text()
    assert len(games[::2]) == len(games[1::2]) == 19

    scheduled, original = games[0]
    path = _result_path(tmp_path, scheduled.game_index)
    path.parent.mkdir()
    path.write_text('{"provenance": {}}', encoding="utf-8")
    with pytest.raises(ValueError, match="different run"):
        _read_completed(path, original, config.max_ply, provenance)
