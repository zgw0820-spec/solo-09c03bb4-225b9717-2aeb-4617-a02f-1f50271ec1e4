"""Upgrade compatibility: jobs processed by the pre-fix release must keep
working with their original job id and download URLs, and must surface
mutually consistent corrected manifests and WAVs after the code upgrade.

The harness seeds a legacy job directory exactly as the old service would
have left it (``source.ogg`` + version-less ``manifest.json`` with the old
wrong intervals + cached WAVs whose sizes match the old sample counts), then
drives the fixed FastAPI app over HTTP.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and not os.environ.get("SALVAGE_FFMPEG"),
    reason="ffmpeg not available",
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.salvage import salvage  # noqa: E402

FFMPEG = os.environ.get("SALVAGE_FFMPEG", shutil.which("ffmpeg") or "ffmpeg")
GOOD = ROOT / "samples" / "good" / "interview_good.ogg"
SECOND_CRC = ROOT / "samples" / "corrupted" / "interview_second_audio_page_crc.ogg"

LEGACY_JOB_ID = "legacyjob000000000000000000000001"
# Intervals produced by the pre-fix engine for the seq-3 CRC recording
# (first WAV kept the 312 pre-skip samples; last segment ran 168 samples
# past the 144000-sample playback endpoint).
OLD_SEGMENTS = [
    {
        "index": 0,
        "start_sample": 0,
        "end_sample": 47040,
        "sample_count": 47040,
        "packet_count": 49,
        "packet_indices": list(range(2, 51)),
    },
    {
        "index": 1,
        "start_sample": 94728,
        "end_sample": 144168,
        "sample_count": 49440,
        "packet_count": 52,
        "packet_indices": list(range(101, 153)),
    },
]
NEW_SEGMENT_TRIPLES = [(0, 46728, 46728), (94728, 144000, 49272)]


def ffmpeg_s16_file(path: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-i", str(path),
            "-ac", "1", "-ar", "48000", "-f", "s16le", "-c:a", "pcm_s16le",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<i2").copy()


def wav_data_s16(wav: bytes) -> np.ndarray:
    data_size = int.from_bytes(wav[40:44], "little")
    return np.frombuffer(wav[44 : 44 + data_size], dtype="<i2").copy()


def _wav_placeholder(sample_count: int) -> bytes:
    """A cached WAV-shaped blob with the OLD expected data length."""
    data = b"\x00" * (sample_count * 2)
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 48000, 96000, 2, 16)
    header += b"data" + struct.pack("<I", len(data))
    return header + data


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SALVAGE_DATA_DIR", str(tmp_path / "data"))
    import importlib

    import app.main as main

    importlib.reload(main)
    with TestClient(main.app) as c:
        yield c, tmp_path / "data"


def _seed_legacy_job(data_dir: Path, corrupted: bytes) -> Path:
    job_dir = data_dir / "jobs" / LEGACY_JOB_ID
    (job_dir / "segments").mkdir(parents=True, exist_ok=True)
    (job_dir / "source.ogg").write_bytes(corrupted)

    # Build the defect/serial section from the current parser (unchanged by the
    # fix) but keep the OLD buggy segment intervals and omit manifest_version.
    report, _segs, _h, _t = salvage(corrupted)
    legacy_manifest = {
        "job_id": LEGACY_JOB_ID,
        "source_filename": "interview_second_audio_page_crc.ogg",
        "sample_rate_hz": 48000,
        "coordinate_origin": "legacy coordinate text",
        "report": {
            "accepted": True,
            "source_size": report.source_size,
            "serial": f"0x{report.serial:08x}",
            "channels": 1,
            "pre_skip": report.pre_skip,
            "defects": report.defects,
            "retained_packet_count": report.retained_packet_count,
            "discarded_packet_count": report.discarded_packet_count,
            "segments": OLD_SEGMENTS,
        },
        "metrics": {
            "manifest_generation_ms": 12.5,
            "first_segment_fetch_ms": 42.5,
            "extra_disk_peak_bytes": 200000,
            "extra_disk_current_bytes": 200000,
        },
    }
    (job_dir / "manifest.json").write_text(
        json.dumps(legacy_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # Already-downloaded (stale) WAV caches from the old release.
    (job_dir / "segments" / "0.wav").write_bytes(_wav_placeholder(47040))
    (job_dir / "segments" / "1.wav").write_bytes(_wav_placeholder(49440))
    return job_dir


def test_legacy_job_manifest_and_wavs_are_corrected_in_place(client):
    c, data_dir = client
    corrupted = SECOND_CRC.read_bytes()
    _seed_legacy_job(data_dir, corrupted)
    ref_s16 = ffmpeg_s16_file(GOOD)

    # Original job id / manifest URL still work and now return corrected data.
    r = c.get(f"/jobs/{LEGACY_JOB_ID}/manifest")
    assert r.status_code == 200, r.text
    manifest = r.json()
    assert manifest["job_id"] == LEGACY_JOB_ID
    assert manifest["manifest_version"] == 2
    segs = manifest["report"]["segments"]
    assert [(s["start_sample"], s["end_sample"], s["sample_count"]) for s in segs] == NEW_SEGMENT_TRIPLES
    # Pre-upgrade timing metrics are preserved (the WAV had been downloaded).
    assert manifest["metrics"]["first_segment_fetch_ms"] == 42.5
    assert manifest["metrics"]["manifest_generation_ms"] == 12.5
    assert any(d["type"] == "bad_crc" and d["page_sequence"] == 3
               for d in manifest["report"]["defects"])

    # The original download URLs now serve corrected WAVs at the same indexes.
    r0 = c.get(f"/jobs/{LEGACY_JOB_ID}/segments/0/wav")
    assert r0.status_code == 200, r0.text
    assert r0.headers["content-type"] == "audio/wav"
    wav0 = r0.content
    count0 = NEW_SEGMENT_TRIPLES[0][2]
    assert int.from_bytes(wav0[40:44], "little") == count0 * 2
    pcm0 = wav_data_s16(wav0)
    assert len(pcm0) == count0
    # First segment no longer carries the 312 encoder reserved samples and is
    # bit-exact with the matching region of a direct decode of the good tape.
    assert np.array_equal(pcm0, ref_s16[0 : count0])

    r1 = c.get(f"/jobs/{LEGACY_JOB_ID}/segments/1/wav")
    assert r1.status_code == 200, r1.text
    wav1 = r1.content
    count1 = NEW_SEGMENT_TRIPLES[1][2]
    assert int.from_bytes(wav1[40:44], "little") == count1 * 2
    pcm1 = wav_data_s16(wav1)
    assert len(pcm1) == count1

    # Manifest and WAVs are mutually consistent on a subsequent read, and the
    # cached WAV is served again (identical bytes, render sidecar present).
    manifest2 = c.get(f"/jobs/{LEGACY_JOB_ID}/manifest").json()
    assert manifest2["report"]["segments"] == segs
    r0b = c.get(f"/jobs/{LEGACY_JOB_ID}/segments/0/wav")
    assert r0b.content == wav0
    job_dir = data_dir / "jobs" / LEGACY_JOB_ID
    assert (job_dir / "segments" / "0.render.json").exists()
    assert (job_dir / "segments" / "1.render.json").exists()

    # Metrics endpoint still reports the preserved first-fetch timing.
    m = c.get(f"/jobs/{LEGACY_JOB_ID}/metrics").json()["metrics"]
    assert m["first_segment_fetch_ms"] == 42.5
    assert m["extra_disk_peak_bytes"] >= len(wav0) + len(wav1)


def test_fresh_upload_of_second_page_crc_is_consistent(client):
    c, _data_dir = client
    r = c.post(
        "/upload",
        files={"file": ("interview_second_audio_page_crc.ogg",
                        SECOND_CRC.read_bytes(), "audio/ogg")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    job_id = body["job_id"]
    segs = body["report"]["segments"]
    assert [(s["start_sample"], s["end_sample"], s["sample_count"]) for s in segs] == NEW_SEGMENT_TRIPLES

    manifest = c.get(f"/jobs/{job_id}/manifest").json()
    assert manifest["manifest_version"] == 2
    assert manifest["report"]["segments"] == segs

    for i, meta in enumerate(segs):
        w = c.get(f"/jobs/{job_id}/segments/{i}/wav")
        assert w.status_code == 200
        assert int.from_bytes(w.content[40:44], "little") == meta["sample_count"] * 2
        assert len(wav_data_s16(w.content)) == meta["sample_count"]

    assert c.get(f"/jobs/{job_id}/segments/9/wav").status_code == 404
    jobs = c.get("/jobs").json()["jobs"]
    assert any(j["job_id"] == job_id for j in jobs)
