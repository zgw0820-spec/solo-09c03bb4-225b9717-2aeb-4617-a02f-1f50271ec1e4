"""Regression tests for the "second audio page CRC" salvage case.

Layout of ``samples/good/interview_good.ogg`` (single logical stream, mono,
48 kHz, packets never cross pages)::

    seq 0  OpusHead (BOS)            granule 0
    seq 1  OpusTags                  granule 0
    seq 2  first audio page  (49 pkts) granule 47040
    seq 3  second audio page (50 pkts) granule 95040   <- CRC flipped
    seq 4  intact audio page (28 pkts) granule 121920
    seq 5  last/EOS audio page (24 pkts) granule 144312

OpusHead pre-skip is 312, so playable sample 0 is raw granule sample 312 and
the true playback endpoint is 144312 - 312 = 144000 (exactly the signal's
3.0 s).  With seq 3 entirely tainted the corrected segments are therefore::

    segment 0 (page seq 2): raw [0, 47040)   -> playable [0, 46728)
    gap (page seq 3):       raw [47040,95040) -> 48000 samples preserved
    segment 1 (seq 4+5):    raw [95040,144312) -> playable [94728,144000)
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app.salvage import render_segment_wav, salvage

from conftest import flip_payload_byte, page_at

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None and not os.environ.get("SALVAGE_FFMPEG"),
    reason="ffmpeg not available",
)

ROOT = Path(__file__).resolve().parents[1]
SECOND_CRC = ROOT / "samples" / "corrupted" / "interview_second_audio_page_crc.ogg"

FFMPEG = os.environ.get("SALVAGE_FFMPEG", shutil.which("ffmpeg") or "ffmpeg")

PRE_SKIP = 312
BAD_SEQ = 3
BAD_OFFSET = 8489
SEG0 = {"start": 0, "end": 46728, "count": 46728, "packets": 49}
SEG1 = {"start": 94728, "end": 144000, "count": 49272, "packets": 52}
GAP_SAMPLES = 48000
PLAYABLE_ENDPOINT = 144000


def ffmpeg_s16(path: Path) -> np.ndarray:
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
    assert wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    data_size = int.from_bytes(wav[40:44], "little")
    assert data_size % 2 == 0
    return np.frombuffer(wav[44 : 44 + data_size], dtype="<i2").copy()


@pytest.fixture(scope="module")
def second_crc_bytes() -> bytes:
    return SECOND_CRC.read_bytes()


@pytest.fixture(scope="module")
def reference_s16(tmp_path_factory) -> np.ndarray:
    ref_path = tmp_path_factory.mktemp("ref") / "good.ogg"
    ref_path.write_bytes((ROOT / "samples" / "good" / "interview_good.ogg").read_bytes())
    return ffmpeg_s16(ref_path)


@pytest.mark.parametrize("corrupt", ["helper", "sample_file"])
def test_second_audio_page_crc_coordinates(corrupt, good_bytes, second_crc_bytes):
    data = flip_payload_byte(good_bytes, BAD_SEQ) if corrupt == "helper" else second_crc_bytes
    report, segments, _head, _tags = salvage(data)

    assert report.accepted is True
    assert report.channels == 1
    assert report.pre_skip == PRE_SKIP
    assert report.discarded_packet_count == 50  # every packet on the bad page
    assert report.retained_packet_count == 101
    assert len(segments) == 2

    bad = [d for d in report.defects if d["type"] == "bad_crc"]
    assert len(bad) == 1
    assert bad[0]["page_sequence"] == BAD_SEQ
    assert bad[0]["offset"] == page_at(data, BAD_SEQ) == BAD_OFFSET

    first, second = segments
    assert (first.start_sample, first.end_sample, first.sample_count) == (
        SEG0["start"], SEG0["end"], SEG0["count"]
    )
    assert first.packet_count == SEG0["packets"]
    assert first.packet_indices == list(range(2, 51))

    assert (second.start_sample, second.end_sample, second.sample_count) == (
        SEG1["start"], SEG1["end"], SEG1["count"]
    )
    assert second.packet_count == SEG1["packets"]
    assert second.packet_indices == list(range(101, 153))

    # The bad page's granule gap is preserved in playable coordinates.
    assert second.start_sample - first.end_sample == GAP_SAMPLES
    # The last segment no longer runs past the original playback endpoint.
    assert second.end_sample == PLAYABLE_ENDPOINT
    assert first.end_sample < second.start_sample <= PLAYABLE_ENDPOINT

    # Every segment PCM is exactly its declared interval length.
    for seg in segments:
        assert len(seg.pcm) == seg.sample_count == seg.end_sample - seg.start_sample
        assert seg.pcm_offset >= 0


def test_first_segment_wav_has_no_encoder_reserved_samples(
    good_bytes, reference_s16
):
    """Segment 0 is the stream prefix: its WAV must start at playable sample 0,
    i.e. the 312 pre-skip reserved samples are removed and the window is
    bit-exact with the corresponding region of a direct ffmpeg decode."""
    data = flip_payload_byte(good_bytes, BAD_SEQ)
    _report, segments, _h, _t = salvage(data)
    wav = render_segment_wav(segments[0])
    pcm = wav_data_s16(wav)

    assert len(pcm) == SEG0["count"]
    assert int.from_bytes(wav[40:44], "little") == SEG0["count"] * 2
    assert np.array_equal(pcm, reference_s16[SEG0["start"] : SEG0["end"]])


def test_last_segment_wav_matches_interval_length(good_bytes):
    data = flip_payload_byte(good_bytes, BAD_SEQ)
    _report, segments, _h, _t = salvage(data)
    wav = render_segment_wav(segments[1])
    pcm = wav_data_s16(wav)

    assert len(pcm) == SEG1["count"]
    assert int.from_bytes(wav[40:44], "little") == SEG1["count"] * 2
    # The rendered window is the anchored raw span (no decoder tail padding).
    assert segments[1].pcm_offset == 0
    assert segments[1].sample_count == SEG1["end"] - SEG1["start"]


def test_committed_sample_matches_runtime_corruption(
    good_bytes, second_crc_bytes
):
    assert second_crc_bytes == flip_payload_byte(good_bytes, BAD_SEQ)
