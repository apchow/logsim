"""A seed must reproduce byte-identical dataset content, matching the committed hash."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from app.cli.main import EXPECTED_HASHES_PATH, _data_key, app
from app.data.normalization import dataset_content_sha256, save_dataset_snapshot
from app.data.synthetic import generate_synthetic_dataset

runner = CliRunner()


def test_same_seed_same_content_hash_despite_generated_at() -> None:
    a = generate_synthetic_dataset(seed=42)
    b = generate_synthetic_dataset(seed=42)
    assert dataset_content_sha256(a) == dataset_content_sha256(b)


def test_different_seed_changes_content_hash() -> None:
    assert dataset_content_sha256(generate_synthetic_dataset(seed=1)) != dataset_content_sha256(
        generate_synthetic_dataset(seed=2)
    )


def test_content_hash_detects_change_that_snapshot_id_misses() -> None:
    """snapshot_id only covers seed/counts/first order; content hash must cover everything."""
    ds = generate_synthetic_dataset(seed=42)
    tampered = ds.model_copy(deep=True)
    last = tampered.orders[-1]
    last.priority = 1 if last.priority != 1 else 2
    assert tampered.snapshot_id == ds.snapshot_id
    assert dataset_content_sha256(tampered) != dataset_content_sha256(ds)


def test_committed_hash_matches_regenerated_default_dataset() -> None:
    committed = json.loads(Path(EXPECTED_HASHES_PATH).read_text("utf-8"))
    key = _data_key(42, 110, 4320.0)
    assert committed[key] == dataset_content_sha256(generate_synthetic_dataset(seed=42))


def test_verify_data_cli_pass_and_fail(tmp_path: Path) -> None:
    ok = runner.invoke(app, ["verify-data"])
    assert ok.exit_code == 0, ok.output
    bad = tmp_path / "hashes.json"
    bad.write_text(json.dumps({_data_key(42, 110, 4320.0): "0" * 64}), encoding="utf-8")
    res = runner.invoke(app, ["verify-data", "--expected", str(bad)])
    assert res.exit_code == 1
    assert "MISMATCH" in res.output


def test_saved_snapshot_roundtrip_matches(tmp_path: Path) -> None:
    ds = generate_synthetic_dataset(seed=42)
    save_dataset_snapshot(ds, tmp_path)
    res = runner.invoke(app, ["verify-data", "--dataset", str(tmp_path)])
    assert res.exit_code == 0, res.output
