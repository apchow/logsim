"""Pilot API: bundle zip upload hardening, background evaluation, progress and reports."""

from __future__ import annotations

import io
import json
import stat
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import pilot
from app.api.main import app

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/byod_template/example"


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("LOGSIM_PILOT_DIR", str(tmp_path / "store"))
    return TestClient(app)


def _zip(files: dict[str, bytes], prefix: str = "") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(prefix + name, data)
    return buf.getvalue()


def _example_files() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(EXAMPLE.iterdir()) if p.is_file()}


def _post_zip(client: TestClient, data: bytes) -> object:
    return client.post("/bundles", content=data, headers={"Content-Type": "application/zip"})


def test_upload_example_bundle_returns_counts_and_same_hash(client: TestClient) -> None:
    committed = json.loads((ROOT / "examples/byod_template/example_report/pilot_report.json").read_text())
    for prefix in ("", "my_bundle/"):
        r = _post_zip(client, _zip(_example_files(), prefix))
        assert r.status_code == 200, r.text
        body = r.json()
        assert len(body["bundle_id"]) == 32
        assert body["counts"]["orders"] == committed["bundle"]["counts"]["orders"]
        # content hash, not path: an uploaded copy is the same dataset as the committed example
        assert body["dataset_sha256"] == committed["bundle"]["dataset_sha256"]
        assert "/" not in json.dumps(body["defaults"]).replace("km/h", "")  # no server paths leak


def test_row_level_error_names_file_row_and_field(client: TestClient) -> None:
    files = _example_files()
    lines = files["orders.csv"].decode().splitlines()
    header = lines[0].split(",")
    row = lines[1].split(",")
    row[header.index("quantity")] = "not-a-number"
    lines[1] = ",".join(row)
    files["orders.csv"] = ("\n".join(lines) + "\n").encode()
    r = _post_zip(client, _zip(files))
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["file"] == "orders.csv"
    assert detail["row"] == 2
    assert "quantity" in (detail["field"] or detail["message"])


@pytest.mark.parametrize(
    ("name", "why"),
    [
        ("../orders.csv", "relative path"),
        ("/etc/orders.csv", "absolute"),
        ("C:/orders.csv", "absolute"),
        ("a/b/orders.csv", "one folder"),
        ("evil.sh", "not a bundle file"),
    ],
)
def test_zip_paths_outside_the_bundle_are_refused(client: TestClient, name: str, why: str) -> None:
    files = _example_files()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, d in files.items():
            if n != "orders.csv":
                zf.writestr(n, d)
        zf.writestr(name, files["orders.csv"])
    r = _post_zip(client, buf.getvalue())
    assert r.status_code == 422
    assert why in r.json()["detail"]["message"]


def test_symlink_entry_is_refused(client: TestClient) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("orders.csv")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    r = _post_zip(client, buf.getvalue())
    assert r.status_code == 422
    assert "symbolic links" in r.json()["detail"]["message"]


def test_zip_bomb_and_oversize_uploads_are_refused(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pilot, "MAX_UNPACKED_BYTES", 1000)
    r = _post_zip(client, _zip({"orders.csv": b"a" * 5000}))
    assert r.status_code == 422 and "unpacked" in r.json()["detail"]["message"]
    monkeypatch.setattr(pilot, "MAX_ZIP_BYTES", 100)
    r = _post_zip(client, b"x" * 101)
    assert r.status_code == 413


def test_not_a_zip_and_wrong_content_type(client: TestClient) -> None:
    assert _post_zip(client, b"hello").status_code == 422
    r = client.post("/bundles", content=_zip(_example_files()), headers={"Content-Type": "text/plain"})
    assert r.status_code == 415


def test_duplicate_table_as_csv_and_parquet_is_refused(client: TestClient) -> None:
    files = _example_files()
    files["orders.parquet"] = b"PAR1"
    r = _post_zip(client, _zip(files))
    assert r.status_code == 422 and "more than once" in r.json()["detail"]["message"]


def test_evaluation_request_validation(client: TestClient) -> None:
    assert client.post("/evaluations", json={"bundle_id": "../../etc"}).status_code == 422
    assert client.post("/evaluations", json={"bundle_id": "0" * 32}).status_code == 404
    assert client.post("/evaluations", json={"bundle_id": "example", "n_seeds": 999}).status_code == 422
    r = client.post("/evaluations", json={"bundle_id": "example", "policies": ["ppo_agent", "fifo_edf"]})
    assert r.status_code == 422
    r = client.post("/evaluations", json={"bundle_id": "example", "scenarios": ["nope"]})
    assert r.status_code == 422
    assert client.get("/evaluations/not-an-id").status_code == 404
    assert client.get("/evaluations/" + "a" * 32 + "/report.json").status_code == 404


def test_evaluation_runs_in_background_with_progress_and_reports(client: TestClient) -> None:
    r = _post_zip(client, _zip(_example_files()))
    bundle_id = r.json()["bundle_id"]
    r = client.post(
        "/evaluations",
        json={
            "bundle_id": bundle_id,
            "n_seeds": 2,
            "scenarios": ["baseline_normal"],
            "policies": ["current_replay", "fifo_edf"],
            "annual_orders": 1000,
            "currency": "USD",
        },
    )
    assert r.status_code == 202, r.text
    job = r.json()
    assert job["total_runs"] == 4
    seen = []
    deadline = time.time() + 120
    while time.time() < deadline:
        state = client.get(f"/evaluations/{job['evaluation_id']}").json()
        seen.append(state["done_runs"])
        if state["state"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert state["state"] == "done", state
    assert state["done_runs"] == state["total_runs"] == 4
    assert seen == sorted(seen)
    report = client.get(f"/evaluations/{job['evaluation_id']}/report.json")
    assert report.headers["x-content-type-options"] == "nosniff"
    data = report.json()
    assert data["n_runs"] == 4
    assert data["bundle"]["source_dir"] == "uploaded bundle"
    assert data["impact"]["economics"]["currency"] == "USD"
    assert {"config_hash", "results_sha256"} <= set(data)
    md = client.get(f"/evaluations/{job['evaluation_id']}/report.md")
    assert md.headers["content-type"].startswith("text/markdown")
    assert data["config_hash"] in md.text


def test_progress_callback_does_not_change_results(tmp_path: Path) -> None:
    from app.data.bundle import load_bundle
    from app.experiments.evaluate import EvaluateConfig, run_evaluation

    ds, rep = load_bundle(EXAMPLE)
    cfg = EvaluateConfig(seeds=(1, 2), scenarios=("baseline_normal",), policies=("current_replay", "fifo_edf"))
    calls: list[tuple[int, int]] = []
    with_cb = run_evaluation(ds, rep, cfg, tmp_path / "a", progress=False, on_run=lambda d, t: calls.append((d, t)))
    without = run_evaluation(ds, rep, cfg, tmp_path / "b", progress=False)
    assert calls == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert with_cb["results_sha256"] == without["results_sha256"]
    assert with_cb["config_hash"] == without["config_hash"]


def test_cors_is_off_by_default(client: TestClient) -> None:
    r = client.get("/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in r.headers
