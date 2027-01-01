"""REST API input hardening: paths stay inside allowed roots, IDs can't escape, errors don't leak."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.api.security import safe_detail
from app.mcp_server.tools import tool_create_scenario
from app.safe_ids import is_safe_id

client = TestClient(app)


@pytest.mark.parametrize(
    "value,ok",
    [
        ("baseline_normal", True),
        ("api-backtest.v2", True),
        ("../escape", False),
        ("/tmp/escape", False),
        ("a/b", False),
        (".hidden", False),
        ("a..b", False),
        ("", False),
        ("x" * 81, False),
    ],
)
def test_is_safe_id(value: str, ok: bool) -> None:
    assert is_safe_id(value) is ok


def test_scenario_id_cannot_write_outside_configs(tmp_path: Path) -> None:
    target = tmp_path / "pwn"
    r = client.post("/scenarios", json={"scenario_id": str(target), "name": "x"})
    assert r.status_code == 422
    assert not (tmp_path / "pwn.yaml").exists()
    r = client.post("/scenarios", json={"scenario_id": "../../pwn", "name": "x"})
    assert r.status_code == 422
    with pytest.raises(ValueError):
        tool_create_scenario(scenario_id="../pwn", name="x")


def test_dataset_path_outside_roots_is_refused() -> None:
    r = client.post("/datasets/validate", json={"dataset_path": "/etc/passwd"})
    assert r.status_code == 403
    assert "root:" not in r.text
    r = client.post("/datasets/validate", params={"dataset_path": "../../../etc/hostname"})
    assert r.status_code == 403
    r = client.post("/simulate", json={"dataset_path": "/etc/passwd", "policy_id": "fifo_edf"})
    assert r.status_code == 403
    r = client.post("/backtest", json={"dataset_path": "/etc", "seeds": [1]})
    assert r.status_code == 403
    r = client.post("/game/run", json={"dataset_path": "../pyproject.toml"})
    assert r.status_code == 403
    r = client.post("/game/batch", json={"dataset_path": "../pyproject.toml"})
    assert r.status_code == 403


def test_routing_adapter_rejects_unsafe_profile_and_scheme() -> None:
    from app.routing.adapters import GeoPoint, OSRMClientAdapter

    with pytest.raises(ValueError):
        OSRMClientAdapter(base_url="file:///etc/passwd")
    adapter = OSRMClientAdapter(base_url="https://router.example.com", cache_path=None)
    with pytest.raises(ValueError):
        adapter.get_route_matrix(
            origins=[GeoPoint(location_id="A", x=0.0, y=0.0, lat=12.97, lon=77.59)],
            destinations=[GeoPoint(location_id="B", x=1.0, y=1.0, lat=12.98, lon=77.60)],
            profile="../../admin",
        )


def test_synthetic_output_dir_outside_roots_is_refused(tmp_path: Path) -> None:
    r = client.post("/datasets/synthetic", json={"output_dir": str(tmp_path / "ds")})
    assert r.status_code == 403
    assert not (tmp_path / "ds").exists()


def test_experiment_name_and_work_size_are_bounded() -> None:
    r = client.post("/backtest", json={"experiment_name": "../../x", "seeds": [1]})
    assert r.status_code == 422
    r = client.post("/backtest", json={"seeds": list(range(51))})
    assert r.status_code == 422
    r = client.post("/datasets/synthetic", json={"orders_per_day": 10_000_000})
    assert r.status_code == 422
    r = client.post(
        "/optimize/routes", json={"orders": [], "vehicles": [], "solver_time_limit_sec": 3600}
    )
    assert r.status_code == 422
    r = client.get("/runs", params={"limit": 10_000_000})
    assert r.status_code == 422


def test_safe_detail_redacts_echoed_input() -> None:
    exc = ValueError(
        "1 validation error\n  Invalid JSON [type=json_invalid, input_value='root:x:0:0:root', input_type=str]"
    )
    text = safe_detail(exc)
    assert "root:x" not in text
    assert "<redacted>" in text


def test_api_key_is_enforced_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGSIM_API_KEY", "test-key-123")
    assert client.get("/health").status_code == 200
    assert client.get("/policies").status_code == 401
    assert client.get("/policies", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/policies", headers={"X-API-Key": "test-key-123"}).status_code == 200
    monkeypatch.delenv("LOGSIM_API_KEY")
    assert client.get("/policies").status_code == 200


def test_tiny_synthetic_horizon_is_rejected_instead_of_hanging() -> None:
    from app.data.synthetic import generate_synthetic_dataset

    with pytest.raises(ValueError):
        generate_synthetic_dataset(seed=42, horizon_minutes=60.0, orders_per_day=10)
    r = client.post("/datasets/synthetic", json={"horizon_minutes": 60, "orders_per_day": 10})
    assert r.status_code == 422
