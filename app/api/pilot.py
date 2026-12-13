"""Pilot evaluation over HTTP: upload a bundle as a zip, run ``evaluate`` in the background, fetch the report.

This is the same evaluation as ``logisticsbt evaluate`` (same engine, same hashes), exposed for the web and
mobile apps. It never changes how anything is simulated.

Hardening, because the zip comes from whoever can reach the server:

* the request body is read in chunks and refused past ``MAX_ZIP_BYTES`` before it is unpacked;
* a zip may only hold the bundle's known table files (``.csv`` / ``.parquet``) and ``bundle.json``,
  optionally inside one top-level folder; anything else (other names, nested folders, ``..``, absolute
  paths, symlinks, encrypted entries) is refused;
* the unpacked size and the number of entries are capped, and every member is read with a byte budget,
  so a zip bomb can't fill the disk;
* ids are random 32-hex tokens and are checked against that pattern before any path is built from them;
* one background worker runs evaluations, and at most ``MAX_QUEUED`` can wait; the seed count is capped.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field, field_validator

from app.data.bundle import OPTIONAL_TABLES, REQUIRED_TABLES, BundleError, load_bundle

MAX_ZIP_BYTES = 10 * 1024 * 1024
MAX_UNPACKED_BYTES = 60 * 1024 * 1024
MAX_ENTRIES = 32
MAX_SEEDS = 20
MAX_QUEUED = 4
MAX_KEPT_BUNDLES = 32
MAX_KEPT_EVALUATIONS = 32

TABLE_NAMES = frozenset((*REQUIRED_TABLES, *OPTIONAL_TABLES, "dispatch_log"))
ALLOWED_FILES = frozenset(
    {f"{t}{ext}" for t in TABLE_NAMES for ext in (".csv", ".parquet")} | {"bundle.json"}
)
_ID = re.compile(r"^[0-9a-f]{32}$")
# "orders.csv row 4 [quantity]: ...", "orders.csv: row 4 [quantity]: ...", "dispatch_log.csv row 3: ...",
# "bundle.json: ...", "vehicles: ..."
_ERR = re.compile(
    r"^(?P<file>[A-Za-z_]+(?:\.(?:csv|parquet|json))?):?"
    r"(?: row (?P<row>\d+))?(?: \[(?P<field>[^\]]*)\])?:? (?P<msg>.*)$",
    re.S,
)

EXAMPLE_BUNDLE = Path(__file__).resolve().parents[2] / "examples" / "byod_template" / "example"

router = APIRouter(tags=["pilot"])


def storage_root() -> Path:
    root = Path(os.environ.get("LOGSIM_PILOT_DIR", "artifacts/pilot-api")).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------------------------------------------------- upload


class ZipRejected(ValueError):
    """The upload is not an acceptable bundle zip (message is safe to show the client)."""


def _member_name(info: zipfile.ZipInfo) -> PurePosixPath:
    raw = info.filename
    if "\\" in raw or raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ZipRejected(f"{raw!r}: absolute or Windows-style paths are not allowed")
    path = PurePosixPath(raw)
    if any(part in ("", ".", "..") for part in path.parts):
        raise ZipRejected(f"{raw!r}: relative path components are not allowed")
    mode = (info.external_attr >> 16) & 0xFFFF
    if stat.S_ISLNK(mode):
        raise ZipRejected(f"{raw!r}: symbolic links are not allowed")
    if info.flag_bits & 0x1:
        raise ZipRejected(f"{raw!r}: encrypted entries are not allowed")
    return path


def unpack_bundle_zip(data: bytes, dest: Path) -> list[str]:
    """Validate and unpack an uploaded bundle zip into the empty folder ``dest``; return the file names."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise ZipRejected("the upload is not a zip file") from exc
    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ENTRIES:
            raise ZipRejected(
                f"the zip has {len(infos)} entries; at most {MAX_ENTRIES} are allowed"
            )
        files: list[tuple[zipfile.ZipInfo, PurePosixPath]] = []
        for info in infos:
            path = _member_name(info)
            if info.is_dir():
                if len(path.parts) > 1:
                    raise ZipRejected(f"{info.filename!r}: nested folders are not allowed")
                continue
            if path.name.startswith(".") or path.parts[0] == "__MACOSX":
                continue  # OS metadata (e.g. .DS_Store, __MACOSX/), never read
            files.append((info, path))
        tops = {p.parts[0] for _, p in files if len(p.parts) == 2}
        if (
            any(len(p.parts) > 2 for _, p in files)
            or len(tops) > 1
            or (tops and any(len(p.parts) == 1 for _, p in files))
        ):
            raise ZipRejected("put the tables at the top of the zip, or inside one folder")
        names: list[str] = []
        stems: set[str] = set()
        declared = sum(i.file_size for i, _ in files)
        if declared > MAX_UNPACKED_BYTES:
            raise ZipRejected(
                f"the unpacked bundle would be {declared} bytes; at most {MAX_UNPACKED_BYTES}"
            )
        budget = MAX_UNPACKED_BYTES
        for info, path in files:
            name = path.name
            if name not in ALLOWED_FILES:
                raise ZipRejected(
                    f"{name!r} is not a bundle file; allowed: {sorted(ALLOWED_FILES)}"
                )
            stem = name.rsplit(".", 1)[0]
            if stem in stems:
                raise ZipRejected(
                    f"{stem!r} is given more than once (as .csv and .parquet, or twice)"
                )
            stems.add(stem)
            out = dest / name
            with zf.open(info) as src, out.open("xb") as fh:
                while chunk := src.read(64 * 1024):
                    budget -= len(chunk)
                    if budget < 0:
                        raise ZipRejected(
                            f"the unpacked bundle is larger than {MAX_UNPACKED_BYTES} bytes"
                        )
                    fh.write(chunk)
            names.append(name)
    if not names:
        raise ZipRejected("the zip has no bundle files")
    return sorted(names)


def bundle_error_detail(exc: BundleError, base: Path) -> dict[str, Any]:
    """Turn a loader message ("orders.csv row 4 [promise_minute]: ...") into fields for the client."""
    msg = str(exc).replace(str(base), "bundle")
    m = _ERR.match(msg)
    if m and (m["row"] or "." in m["file"] or m["file"] in TABLE_NAMES):
        return {
            "file": m["file"],
            "row": int(m["row"]) if m["row"] else None,
            "field": m["field"] or None,
            "message": m["msg"],
        }
    return {"file": None, "row": None, "field": None, "message": msg}


UPLOADED_DATASET_ID = "uploaded-bundle"


def _dataset_id(bundle_dir: Path) -> str | None:
    """The loader names a dataset after bundle.json's "name", else after its folder. Uploads live in random
    folders, so without a name they get one fixed id: the same zip then gives the same dataset and config hashes
    on every upload, and the upload reply matches the report."""
    manifest = bundle_dir / "bundle.json"
    if manifest.is_file():
        try:
            name = json.loads(manifest.read_text(encoding="utf-8")).get("name")
        except (ValueError, AttributeError):
            name = None
        if isinstance(name, str) and name.strip():
            return None
    return UPLOADED_DATASET_ID


def _prune(directory: Path, keep: int, protect: frozenset[str] = frozenset()) -> None:
    entries = sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_dir() and _ID.fullmatch(p.name) and p.name not in protect
        ),
        key=lambda p: p.stat().st_mtime,
    )
    for old in entries[: max(0, len(entries) - keep)]:
        shutil.rmtree(old, ignore_errors=True)


async def _read_limited(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit:
        raise HTTPException(status_code=413, detail=f"the zip is larger than {limit} bytes")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > limit:
            raise HTTPException(status_code=413, detail=f"the zip is larger than {limit} bytes")
    return bytes(buf)


@router.post(
    "/bundles",
    summary="Upload a bundle zip and validate it",
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {"application/zip": {"schema": {"type": "string", "format": "binary"}}},
        }
    },
)
async def upload_bundle(request: Request) -> JSONResponse:
    """Upload your tables as a raw `application/zip` body; returns row counts or a 422 naming the file and row."""
    ctype = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if ctype not in ("application/zip", "application/x-zip-compressed", "application/octet-stream"):
        raise HTTPException(
            status_code=415,
            detail="send the zip as the raw request body with Content-Type: application/zip",
        )
    data = await _read_limited(request, MAX_ZIP_BYTES)
    root = storage_root() / "bundles"
    root.mkdir(parents=True, exist_ok=True)
    bundle_id = uuid.uuid4().hex
    work = Path(tempfile.mkdtemp(prefix="upload-", dir=root))
    try:
        try:
            files = unpack_bundle_zip(data, work)
        except ZipRejected as exc:
            raise HTTPException(
                status_code=422,
                detail={"file": None, "row": None, "field": None, "message": str(exc)},
            ) from exc
        try:
            _, report = load_bundle(work, dataset_id=_dataset_id(work))
        except BundleError as exc:
            raise HTTPException(status_code=422, detail=bundle_error_detail(exc, work)) from exc
        except ValueError as exc:  # strict CSV reader (e.g. duplicate headers)
            raise HTTPException(
                status_code=422,
                detail={
                    "file": None,
                    "row": None,
                    "field": None,
                    "message": str(exc).replace(str(work), "bundle"),
                },
            ) from exc
        final = root / bundle_id
        work.rename(final)
    finally:
        if work.exists():
            shutil.rmtree(work, ignore_errors=True)
    with _lock:
        in_use = frozenset(j.bundle_id for j in _jobs.values() if j.state in ("queued", "running"))
    _prune(root, MAX_KEPT_BUNDLES, protect=in_use)
    return JSONResponse(
        {
            "bundle_id": bundle_id,
            "files": files,
            "counts": report.counts,
            "tables_loaded": report.tables_loaded,
            "defaults": report.defaults,
            "dataset_sha256": report.dataset_sha256,
            "synthetic": report.synthetic,
            "has_dispatch_log": bool(report.dispatch_log),
        }
    )


# --------------------------------------------------------------------------------------- evaluate


class EvaluationRequest(BaseModel):
    bundle_id: str = Field(
        description='An id from POST /bundles, or "example" for the repo\'s example bundle'
    )
    first_seed: int = Field(default=1, ge=0, le=1_000_000)
    n_seeds: int = Field(default=10, ge=2, le=MAX_SEEDS)
    scenarios: list[str] | None = Field(default=None, max_length=16)
    policies: list[str] | None = Field(default=None, max_length=16)
    annual_orders: int | None = Field(default=None, ge=1, le=10**12)
    currency: str = Field(default="cost units", max_length=24)
    currency_per_cost_unit: float = Field(default=1.0, gt=0, le=1e9)
    value_per_on_time_order: float | None = Field(default=None, ge=0, le=1e9)

    @field_validator("bundle_id")
    @classmethod
    def _bundle_id(cls, v: str) -> str:
        if v != "example" and not _ID.match(v):
            raise ValueError('must be an id from POST /bundles or "example"')
        return v

    @field_validator("currency")
    @classmethod
    def _currency(cls, v: str) -> str:
        v = v.strip() or "cost units"
        if not re.fullmatch(r"[\w .$€£¥₹-]{1,24}", v):
            raise ValueError("letters, digits, spaces and currency signs only")
        return v


State = Literal["queued", "running", "done", "failed"]


@dataclass
class Evaluation:
    evaluation_id: str
    bundle_id: str = "example"
    state: State = "queued"
    done_runs: int = 0
    total_runs: int = 0
    error: str | None = None
    created: float = field(default_factory=time.time)

    def public(self) -> dict[str, Any]:
        return {
            "evaluation_id": self.evaluation_id,
            "state": self.state,
            "done_runs": self.done_runs,
            "total_runs": self.total_runs,
            "error": self.error,
        }


_jobs: dict[str, Evaluation] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="logsim-evaluate")


def _safe_id(value: str) -> str:
    """A 32-hex id rebuilt from its parsed value, so no request text ever reaches a path."""
    if not _ID.fullmatch(value):
        raise HTTPException(status_code=404, detail="unknown id")
    return uuid.UUID(hex=value).hex


def _child_dir(kind: str, value: str) -> Path:
    root = (storage_root() / kind).resolve()
    path = (root / _safe_id(value)).resolve()
    if path.parent != root:
        raise HTTPException(status_code=404, detail="unknown id")
    return path


def _bundle_dir(bundle_id: str) -> Path:
    if bundle_id == "example":
        return EXAMPLE_BUNDLE
    path = _child_dir("bundles", bundle_id)
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="unknown bundle_id; upload the zip again")
    return path


def _eval_dir(evaluation_id: str) -> Path:
    return _child_dir("evaluations", evaluation_id)


def _has_dispatch_log(bundle_dir: Path) -> bool:
    return any((bundle_dir / f"dispatch_log.{ext}").is_file() for ext in ("csv", "parquet"))


def _plan_policies(req: EvaluationRequest, has_log: bool) -> tuple[tuple[str, ...], str]:
    """(policies, baseline), the same way the CLI picks them. The baseline is always run: a chosen subset
    that leaves it out gets it added, since every result is a comparison against it."""
    from app.experiments.evaluate import DEFAULT_EVAL_POLICIES, HISTORY_REPLAY

    if req.policies:
        chosen = tuple(dict.fromkeys(req.policies))
    else:
        chosen = ((HISTORY_REPLAY,) if has_log else ()) + tuple(DEFAULT_EVAL_POLICIES)
    baseline = HISTORY_REPLAY if HISTORY_REPLAY in chosen else "current_replay"
    if baseline not in chosen:
        chosen = (baseline, *chosen)
    return chosen, baseline


def _run(job: Evaluation, req: EvaluationRequest, bundle_dir: Path) -> None:
    from app.experiments.evaluate import (
        DEFAULT_EVAL_SCENARIOS,
        Economics,
        EvaluateConfig,
        impact_projection,
        run_evaluation,
        write_pilot_outputs,
    )

    out = _eval_dir(job.evaluation_id)
    try:
        job.state = "running"
        dataset_id = None if req.bundle_id == "example" else _dataset_id(bundle_dir)
        dataset, report = load_bundle(bundle_dir, dataset_id=dataset_id)
        chosen, baseline = _plan_policies(req, bool(report.dispatch_log))
        cfg = EvaluateConfig(
            seeds=tuple(range(req.first_seed, req.first_seed + req.n_seeds)),
            scenarios=tuple(req.scenarios) if req.scenarios else DEFAULT_EVAL_SCENARIOS,
            policies=chosen,
            baseline=baseline,
        )

        def tick(done: int, total: int) -> None:
            job.done_runs, job.total_runs = done, total

        result = run_evaluation(dataset, report, cfg, out / "work", progress=False, on_run=tick)
        if req.annual_orders is not None:
            econ = Economics(
                req.annual_orders,
                req.currency,
                req.currency_per_cost_unit,
                req.value_per_on_time_order,
            )
            result["impact"] = impact_projection(result, econ)
        # never reveal server paths to the client
        result["bundle"]["source_dir"] = (
            "examples/byod_template/example" if req.bundle_id == "example" else "uploaded bundle"
        )
        write_pilot_outputs(result, out)
        shutil.rmtree(out / "work", ignore_errors=True)
        job.state = "done"
    except (BundleError, ValueError, KeyError) as exc:
        job.error = str(exc).replace(str(bundle_dir), "bundle").replace(str(out), "work")
        job.state = "failed"
    except Exception:  # noqa: BLE001 - a crash must not leave the job "running" forever
        job.error = "the evaluation failed on the server; check the server log"
        job.state = "failed"


@router.post("/evaluations", status_code=202, summary="Start a pilot evaluation")
def start_evaluation(req: EvaluationRequest) -> dict[str, Any]:
    """Start `evaluate` on an uploaded bundle (or "example") in the background; poll GET /evaluations/{id}."""
    from app.experiments.evaluate import DEFAULT_EVAL_SCENARIOS, HISTORY_REPLAY
    from app.experiments.scenarios import load_scenarios
    from app.policies.registry import available_policy_ids

    known_policies = (set(available_policy_ids()) - {"ppo_agent"}) | {HISTORY_REPLAY}
    if req.policies and (bad := sorted(set(req.policies) - known_policies)):
        raise HTTPException(status_code=422, detail=f"unknown or unsupported policies {bad}")
    if req.scenarios and (bad := sorted(set(req.scenarios) - set(load_scenarios()))):
        raise HTTPException(status_code=422, detail=f"unknown scenarios {bad}")
    with _lock:
        # Look the bundle up and register the job under the same lock that upload pruning takes, so a queued
        # job's bundle can't be pruned before it runs.
        bundle_dir = _bundle_dir(req.bundle_id)
        has_log = _has_dispatch_log(bundle_dir)
        if req.policies and HISTORY_REPLAY in req.policies and not has_log:
            raise HTTPException(
                status_code=422, detail=f"{HISTORY_REPLAY} needs a dispatch_log table in the bundle"
            )
        chosen, _ = _plan_policies(req, has_log)
        total = req.n_seeds * len(req.scenarios or DEFAULT_EVAL_SCENARIOS) * len(chosen)
        waiting = sum(1 for j in _jobs.values() if j.state in ("queued", "running"))
        if waiting >= MAX_QUEUED:
            raise HTTPException(
                status_code=429, detail="the server is busy; try again when a run finishes"
            )
        job = Evaluation(uuid.uuid4().hex, bundle_id=req.bundle_id, total_runs=total)
        _jobs[job.evaluation_id] = job
        finished = sorted(
            (j for j in _jobs.values() if j.state in ("done", "failed")), key=lambda j: j.created
        )
        for old in finished[: max(0, len(finished) - MAX_KEPT_EVALUATIONS)]:
            _jobs.pop(old.evaluation_id, None)
            shutil.rmtree(_eval_dir(old.evaluation_id), ignore_errors=True)
    _executor.submit(_run, job, req, bundle_dir)
    return job.public()


def _job(evaluation_id: str) -> Evaluation:
    if not _ID.fullmatch(evaluation_id) or evaluation_id not in _jobs:
        raise HTTPException(status_code=404, detail="unknown evaluation id")
    return _jobs[evaluation_id]


@router.get("/evaluations/{evaluation_id}", summary="Evaluation state and progress")
def get_evaluation(evaluation_id: str) -> dict[str, Any]:
    """State (queued, running, done, failed) and how many runs are finished out of the total."""
    return _job(evaluation_id).public()


def _report_file(evaluation_id: str, name: str) -> Path:
    job = _job(evaluation_id)
    if job.state != "done":
        raise HTTPException(status_code=409, detail=f"the evaluation is {job.state}")
    return _eval_dir(job.evaluation_id) / name


@router.get("/evaluations/{evaluation_id}/report.json", summary="Pilot report as JSON")
def get_report_json(evaluation_id: str) -> JSONResponse:
    """Every number of the pilot report, with config, results and dataset hashes."""
    data = json.loads(_report_file(evaluation_id, "pilot_report.json").read_text(encoding="utf-8"))
    return JSONResponse(data, headers={"X-Content-Type-Options": "nosniff"})


@router.get("/evaluations/{evaluation_id}/report.md", summary="Pilot report as Markdown")
def get_report_md(evaluation_id: str) -> PlainTextResponse:
    """The human-readable pilot report (`text/markdown`)."""
    text = _report_file(evaluation_id, "pilot_report.md").read_text(encoding="utf-8")
    return PlainTextResponse(
        text,
        media_type="text/markdown; charset=utf-8",
        headers={"X-Content-Type-Options": "nosniff"},
    )
