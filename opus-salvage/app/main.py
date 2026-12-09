"""FastAPI service for salvaging damaged mono Ogg Opus oral-history recordings."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse

from . import salvage as salvage_mod
from .salvage import HeaderRejected, segment_render_key
from .storage import JobMetrics, JobStore, MANIFEST_VERSION, Timer

MAX_UPLOAD_BYTES = int(os.environ.get("SALVAGE_MAX_BYTES", str(200 * 1024 * 1024)))


def _data_dir() -> Path:
    return Path(os.environ.get("SALVAGE_DATA_DIR", "/data"))


def _store() -> JobStore:
    # Built lazily so tests (and env changes) get a store rooted at the current
    # SALVAGE_DATA_DIR without reloading the module.
    return JobStore(_data_dir())


def reconcile_manifest(store: JobStore, job_id: str, manifest: dict) -> dict:
    """Bring a stored manifest up to the current engine semantics.

    Jobs produced by an older release keep their original ``job_id`` and URLs:
    the stored ``source.ogg`` is re-analysed and, when the manifest is legacy or
    its segment/defect model differs from the current engine output, the
    manifest is rewritten atomically in place.  Original timing/metric fields
    (e.g. ``first_segment_fetch_ms`` from a pre-upgrade download) are preserved.
    A job whose source is missing or whose header is now rejected is left
    untouched rather than turning a readable job into an error.
    """
    try:
        raw = store.source_path(job_id).read_bytes()
        report, _segments, _head, _tags = salvage_mod.salvage(raw)
    except FileNotFoundError:
        return manifest
    except HeaderRejected:
        return manifest

    stored_report = manifest.get("report") or {}
    current = (
        manifest.get("manifest_version") == MANIFEST_VERSION
        and stored_report.get("segments") == report.segments
        and stored_report.get("defects") == report.defects
        and stored_report.get("retained_packet_count") == report.retained_packet_count
        and stored_report.get("discarded_packet_count") == report.discarded_packet_count
    )
    if current:
        return manifest

    metrics = dict(manifest.get("metrics") or {})
    meter = store.disk_meter(job_id)
    current_bytes, peak_bytes = meter.snapshot()
    metrics["extra_disk_current_bytes"] = current_bytes
    metrics["extra_disk_peak_bytes"] = max(
        int(peak_bytes), int(metrics.get("extra_disk_peak_bytes") or 0)
    )
    payload = store.manifest_payload(
        job_id, manifest.get("source_filename") or "upload.ogg", report, metrics
    )
    store.write_manifest(job_id, payload)
    return payload


app = FastAPI(
    title="Ogg Opus Salvage Service",
    version="1.0.0",
    description=(
        "Accepts single-logical-stream mono Ogg Opus uploads, reports every "
        "recoverable defect with byte offsets, and exposes the salvageable audio "
        "as gap-free segments downloadable as 16-bit PCM WAV."
    ),
)


@app.get("/health", tags=["service"])
def health() -> dict:
    return {"status": "ok", "data_dir": str(_data_dir())}


@app.post("/upload", tags=["salvage"])
async def upload(file: UploadFile = File(..., description="mono Ogg Opus recording")) -> dict:
    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="uploaded file is empty")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"file is {len(raw)} bytes, limit is {MAX_UPLOAD_BYTES} bytes",
        )

    store = _store()
    # Header damage must reject the upload without leaving job state behind,
    # so the next upload is unaffected.
    try:
        with Timer() as parse_timer:
            report, _segments, _head, _tags = salvage_mod.salvage(raw)
    except HeaderRejected as exc:
        return JSONResponse(
            status_code=422,
            content={
                "accepted": False,
                "status": "rejected",
                "filename": file.filename,
                "reason": exc.reason,
                "defects": [d.to_dict() for d in exc.defects],
            },
        )

    job_id, _jdir = store.create_job()
    source = store.source_path(job_id)
    with open(source, "wb") as fh:
        fh.write(raw)
    meter = store.disk_meter(job_id)

    metrics = JobMetrics(manifest_ms=parse_timer.elapsed_ms)
    store.save_manifest(job_id, file.filename or "upload.ogg", report, metrics)
    current, peak = meter.snapshot()
    metrics.extra_disk_current_bytes = current
    metrics.extra_disk_peak_bytes = peak
    store.save_manifest(job_id, file.filename or "upload.ogg", report, metrics)

    return {
        "accepted": True,
        "job_id": job_id,
        "filename": file.filename,
        "manifest": f"/jobs/{job_id}/manifest",
        "report": {
            "source_size": report.source_size,
            "retained_packet_count": report.retained_packet_count,
            "discarded_packet_count": report.discarded_packet_count,
            "segments": report.segments,
            "defects": report.defects,
        },
        "metrics": metrics.to_dict(),
    }


@app.get("/jobs", tags=["salvage"])
def list_jobs() -> dict:
    return {"jobs": _store().list_jobs()}


@app.get("/jobs/{job_id}/manifest", tags=["salvage"])
def get_manifest(job_id: str) -> dict:
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    manifest = store.load_manifest(job_id)
    # Upgrade manifests written by older releases in place, so the original
    # manifest URL always returns the current, coordinate-correct analysis.
    return reconcile_manifest(store, job_id, manifest)


@app.get("/jobs/{job_id}/segments/{index}/wav", tags=["salvage"])
def get_segment_wav(job_id: str, index: int):
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    manifest = store.load_manifest(job_id)
    manifest = reconcile_manifest(store, job_id, manifest)
    segments_meta = manifest["report"]["segments"]
    if index < 0 or index >= len(segments_meta):
        raise HTTPException(
            status_code=404,
            detail=f"segment {index} does not exist; manifest has {len(segments_meta)} segment(s)",
        )
    meta = segments_meta[index]

    # Re-run the salvage analysis from the stored original to obtain the PCM
    # window, then cache the rendered WAV (keyed so stale pre-upgrade caches are
    # replaced).  Timing covers the full first fetch.
    with Timer() as fetch_timer:
        raw = store.source_path(job_id).read_bytes()
        _report, parsed_segments, _h, _t = salvage_mod.salvage(raw)
        if index >= len(parsed_segments):
            raise HTTPException(status_code=500, detail="segment disappeared on re-analysis")
        meter = store.disk_meter(job_id)
        segment = parsed_segments[index]
        path = store.render_wav_if_needed(
            job_id, segment, render_key=segment_render_key(segment)
        )
        current, peak = meter.snapshot()

    metrics = manifest.get("metrics", {})
    if metrics.get("first_segment_fetch_ms") is None:
        metrics["first_segment_fetch_ms"] = round(fetch_timer.elapsed_ms, 3)
    metrics["extra_disk_current_bytes"] = current
    metrics["extra_disk_peak_bytes"] = max(peak, metrics.get("extra_disk_peak_bytes", 0))
    manifest["metrics"] = metrics
    store.write_manifest(job_id, manifest)

    return FileResponse(
        path,
        media_type="audio/wav",
        filename=f"{job_id}_segment_{index}_{meta['start_sample']}-{meta['end_sample']}.wav",
    )


@app.get("/jobs/{job_id}/metrics", tags=["salvage"])
def get_metrics(job_id: str) -> dict:
    store = _store()
    if not store.exists(job_id):
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    manifest = store.load_manifest(job_id)
    current, peak = store.disk_meter(job_id).snapshot()
    metrics = dict(manifest.get("metrics", {}))
    metrics["extra_disk_peak_bytes"] = max(peak, metrics.get("extra_disk_peak_bytes", 0))
    metrics["extra_disk_current_bytes"] = current
    return {"job_id": job_id, "metrics": metrics}
