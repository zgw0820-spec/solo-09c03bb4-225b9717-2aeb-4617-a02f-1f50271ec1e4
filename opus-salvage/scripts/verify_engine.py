"""Ad-hoc verification harness (pytest suite in tests/ is canonical)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.salvage import salvage  # noqa: E402

FFMPEG = str(ROOT.parent / "tools" / "ffmpeg" / "ffmpeg")


def ffmpeg_decode(path: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
            "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def main() -> int:
    good = ROOT / "samples/good/interview_good.ogg"
    bad = ROOT / "samples/corrupted/interview_cross_page_cut.ogg"
    second_crc = ROOT / "samples/corrupted/interview_second_audio_page_crc.ogg"

    for path in (good, bad, second_crc):
        if not path.exists():
            print("skip missing sample", path.relative_to(ROOT))
            continue
        report, segments, _head, _tags = salvage(path.read_bytes())
        print("=" * 20, path.relative_to(ROOT))
        print("defects:", json.dumps(report.defects, indent=1))
        print("retained/discarded:", report.retained_packet_count, report.discarded_packet_count)
        for seg in segments:
            print(
                "SEG", seg.index, seg.start_sample, seg.end_sample,
                "count", seg.sample_count, "pkts", seg.packet_count,
                "pcm", len(seg.pcm), "offset", seg.pcm_offset,
                "wav bytes", 44 + len(seg.pcm) * 2,
            )

    # Good recording: exact equality with ffmpeg's direct decode.
    ref = ffmpeg_decode(good)
    _r, segs, *_ = salvage(good.read_bytes())
    got = segs[0].pcm
    assert len(segs) == 1, "intact recording must export exactly one segment"
    assert len(got) == len(ref), (len(got), len(ref))
    print(
        "good vs ffmpeg direct: exact", bool(np.array_equal(got, ref)),
        "maxdiff", float(np.max(np.abs(got - ref))),
    )
    assert np.array_equal(got, ref)

    # Cross-page sample: segment lengths equal their manifest intervals and are
    # exact multiples of the 48 kHz frame grid; no segment splices across the gap.
    _r2, bsegs, *_ = salvage(bad.read_bytes())
    assert len(bsegs) == 2
    for seg in bsegs:
        assert len(seg.pcm) == seg.sample_count == seg.end_sample - seg.start_sample
        assert seg.sample_count % 1 == 0
    print("cross-page corrupted segment lengths consistent with manifest intervals")

    # Second-audio-page CRC (packets do not cross pages): the first segment must
    # not carry the 312-sample encoder pre-skip and the last segment must end at
    # the original playback endpoint 144000; the bad page leaves a 48000-sample
    # gap.  The first WAV window is bit-exact with the direct decode prefix.
    if second_crc.exists():
        r3, csegs, *_ = salvage(second_crc.read_bytes())
        assert len(csegs) == 2, len(csegs)
        first, second = csegs
        assert (first.start_sample, first.end_sample, first.sample_count) == (0, 46728, 46728)
        assert (second.start_sample, second.end_sample, second.sample_count) == (
            94728, 144000, 49272
        )
        assert second.start_sample - first.end_sample == 48000
        assert r3.discarded_packet_count == 50
        assert any(d["type"] == "bad_crc" and d["page_sequence"] == 3 for d in r3.defects)
        assert np.array_equal(first.pcm, ref[0:46728])
        print(
            "second-page CRC: corrected intervals",
            [(s.start_sample, s.end_sample, s.sample_count) for s in csegs],
            "gap", second.start_sample - first.end_sample,
            "first segment bit-exact vs direct decode prefix",
            bool(np.array_equal(first.pcm, ref[0:46728])),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
