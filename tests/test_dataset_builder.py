import hashlib
import json
import textwrap
from itertools import islice
from pathlib import Path

import chess

from mcchess.data import build_dataset

DRAW = textwrap.dedent("""\
    [Event "Draw {i}"]
    [Result "1/2-1/2"]

    1. e4 e5 2. Nf3 Nf6 1/2-1/2

    """)


def write_pgn(path, n_games):
    board = chess.Board()
    lines = (
        board.variation_san([white, black])
        for white in board.legal_moves
        for black in black_replies(board, white)
    )
    records = [
        DRAW.format(i=i).replace("1. e4 e5 2. Nf3 Nf6", line)
        for i, line in enumerate(islice(lines, n_games))
    ]
    path.write_text("\n".join(records), encoding="utf-8")


def black_replies(board: chess.Board, white: chess.Move) -> list[chess.Move]:
    after_white = board.copy()
    after_white.push(white)
    return list(after_white.legal_moves)


def build(tmp_path, *, n_games=10, seed=0, name="ds"):
    src = tmp_path / "raw.pgn"
    write_pgn(src, n_games)
    out = tmp_path / "processed" / name
    manifest = tmp_path / "manifests" / f"{name}.json"
    build_dataset(
        src, out, manifest,
        source_description=f"fixture {name}",
        split_ratios=(0.6, 0.2, 0.2),
        split_seed=seed,
    )
    return out, manifest


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_writes_shards_and_manifest(tmp_path):
    out, manifest_path = build(tmp_path)
    for name in ("train.jsonl", "val.jsonl", "test.jsonl"):
        assert (out / name).exists()

    m = json.loads(manifest_path.read_text())
    required = {
        "source", "source_description", "source_checksum",
        "num_games_raw", "num_games_used", "num_games_skipped",
        "num_games_skipped_corrupt", "num_games_skipped_unknown_result",
        "num_games_skipped_filter", "num_duplicate_games", "num_positions",
        "filters", "split", "split_seed",
        "created_at", "code_version", "schema_version",
    }
    assert required.issubset(m.keys())
    assert m["num_games_raw"] == 10
    assert m["num_games_used"] == 10
    assert m["num_games_skipped"] == 0
    assert m["num_games_skipped_corrupt"] == 0
    assert m["num_games_skipped_unknown_result"] == 0
    assert m["num_games_skipped_filter"] == 0
    assert m["num_duplicate_games"] == 0
    assert m["schema_version"] == 2
    assert m["split_seed"] == 0
    assert m["split"]["ratios"] == [0.6, 0.2, 0.2]


def test_split_is_by_game_not_position(tmp_path):
    out, _ = build(tmp_path)
    ids = {split: {s["game_id"] for s in read_jsonl(out / f"{split}.jsonl")}
           for split in ("train", "val", "test")}
    assert ids["train"].isdisjoint(ids["val"])
    assert ids["train"].isdisjoint(ids["test"])
    assert ids["val"].isdisjoint(ids["test"])


def test_split_is_deterministic_under_seed(tmp_path_factory):
    def run(seed, label):
        td = tmp_path_factory.mktemp(label)
        out, _ = build(td, n_games=40, seed=seed)
        return {split: {s["game_id"] for s in read_jsonl(out / f"{split}.jsonl")}
                for split in ("train", "val", "test")}

    assert run(0, "a") == run(0, "b")
    assert run(0, "c") != run(123, "d")


def test_manifest_counts_match_files(tmp_path):
    out, manifest_path = build(tmp_path)
    m = json.loads(manifest_path.read_text())
    total = sum(len(read_jsonl(out / f"{split}.jsonl"))
                for split in ("train", "val", "test"))
    assert m["num_positions"] == total
    assert m["num_games_used"] + m["num_games_skipped"] == m["num_games_raw"]


def test_normalized_mainline_duplicates_and_conflicting_results(tmp_path):
    pgn = tmp_path / "games.pgn"
    original = DRAW.format(i=0)
    duplicate = DRAW.format(i=1).replace("e4 e5", "e4 {comment} (1. d4) e5")
    conflicting = DRAW.format(i=2).replace("1/2-1/2", "1-0")
    conflicting_duplicate = conflicting.replace("Draw 2", "Another export")
    later_start = chess.Board()
    later_start.halfmove_clock = 1
    other_setup = DRAW.format(i=4).replace(
        '[Result "1/2-1/2"]', f'[Result "1/2-1/2"]\n[SetUp "1"]\n[FEN "{later_start.fen()}"]',
    )
    pgn.write_text(
        "\n".join([original, duplicate, conflicting, conflicting_duplicate, other_setup]),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    manifest_path = build_dataset(pgn, out, out / "manifest.json", split_ratios=(0.8, 0.1, 0.1))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["duplicate_policy"] == "keep_first_per_starting_fen_mainline_and_result"
    assert manifest["num_games_raw"] == 5
    assert manifest["num_games_used"] == 3
    assert manifest["num_games_skipped"] == manifest["num_duplicate_games"] == 2
    assert manifest["num_positions"] == 12
    val_rows = read_jsonl(out / "val.jsonl")
    assert {(row["game_id"], row["result"]) for row in val_rows} == {
        ("g000000", "1/2-1/2"), ("g000002", "1-0"),
    }
    assert {row["game_id"] for row in read_jsonl(out / "train.jsonl")} == {"g000004"}


def test_source_checksum_hashes_raw_bytes_without_read_bytes(tmp_path, monkeypatch):
    pgn = tmp_path / "games.pgn"
    raw = DRAW.format(i=0).replace("Draw", "Échecs").replace("\n", "\r\n").encode("utf-8")
    pgn.write_bytes(raw)

    def disallow_read_bytes(_path: Path) -> bytes:
        raise AssertionError("dataset builder must stream the PGN checksum")

    monkeypatch.setattr(Path, "read_bytes", disallow_read_bytes)
    manifest_path = build_dataset(pgn, tmp_path / "out", tmp_path / "manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_checksum"] == hashlib.sha256(raw).hexdigest()


def test_progress_enabled_build_writes_dataset(tmp_path):
    src = tmp_path / "raw.pgn"
    write_pgn(src, 2)
    out = tmp_path / "processed" / "ds"
    manifest_path = tmp_path / "manifests" / "ds.json"

    build_dataset(
        src,
        out,
        manifest_path,
        split_ratios=(0.6, 0.2, 0.2),
        split_seed=0,
        show_progress=True,
    )

    assert (out / "train.jsonl").exists()
    assert json.loads(manifest_path.read_text())["num_games_raw"] == 2


def test_corrupt_and_unknown_are_counted(tmp_path):
    good = DRAW.format(i=0)
    corrupt = textwrap.dedent("""\
        [Event "Corrupt"]
        [Result "1-0"]

        1. Ke2 e5 1-0
        """)
    unknown = textwrap.dedent("""\
        [Event "Unknown"]
        [Result "*"]

        1. e4 e5 *
        """)
    (tmp_path / "raw.pgn").write_text("\n".join([good, corrupt, unknown]))
    out = tmp_path / "processed" / "ds"
    manifest_path = tmp_path / "manifests" / "ds.json"
    build_dataset(tmp_path / "raw.pgn", out, manifest_path,
                  split_ratios=(0.6, 0.2, 0.2), split_seed=0)
    m = json.loads(manifest_path.read_text())
    assert m["num_games_raw"] == 3
    assert m["num_games_used"] == 1
    assert m["num_games_skipped"] == 2
    assert m["num_games_skipped_corrupt"] == 1
    assert m["num_games_skipped_unknown_result"] == 1


def test_rating_filter_is_applied_and_counted(tmp_path):
    accepted = textwrap.dedent("""\
        [Event "Rated Blitz game"]
        [WhiteElo "2100"]
        [BlackElo "2050"]
        [Result "1-0"]

        1. e4 e5 1-0
        """)
    rejected = textwrap.dedent("""\
        [Event "Rated Blitz game"]
        [WhiteElo "2100"]
        [BlackElo "1900"]
        [Result "1-0"]

        1. e4 e5 1-0
        """)
    (tmp_path / "raw.pgn").write_text("\n".join([rejected, accepted]))
    out = tmp_path / "processed" / "ds"
    manifest_path = tmp_path / "manifests" / "ds.json"
    build_dataset(
        tmp_path / "raw.pgn",
        out,
        manifest_path,
        split_ratios=(0.6, 0.2, 0.2),
        split_seed=0,
        filters={"min_elo": 2000, "min_elo_mode": "both", "require_rated": True},
    )

    m = json.loads(manifest_path.read_text())
    assert m["num_games_raw"] == 2
    assert m["num_games_used"] == 1
    assert m["num_games_skipped_filter"] == 1
    assert m["num_games_skipped"] == 1
    assert m["num_duplicate_games"] == 0
