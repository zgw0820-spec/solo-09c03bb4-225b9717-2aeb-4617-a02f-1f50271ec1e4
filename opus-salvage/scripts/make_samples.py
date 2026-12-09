#!/usr/bin/env python3
"""Generate the delivered sample recordings.

Run from the repository root:

    python scripts/make_samples.py

Outputs
-------
samples/good/interview_good.ogg
    A perfectly valid mono Ogg Opus recording (48 kHz, ~3 s of mixed tone).

samples/corrupted/interview_cross_page_cut.ogg
    The same audio with one interior audio page split in two: exactly one Opus
    packet is made to span the new page boundary, and the continuation page is
    then byte-corrupted so its CRC fails.  That cross-gap packet must be
    discarded whole, while the complete packets on both sides survive as two
    independently downloadable segments.

samples/corrupted/interview_second_audio_page_crc.ogg
    The intact recording with one payload byte of the *second audio page*
    (Ogg sequence 3) flipped so its CRC fails.  No packet crosses a page
    boundary; the bad page's 50 packets are discarded, while the first audio
    page before it and the two audio pages after it survive as two segments
    whose coordinates keep the bad page's full granule gap.

The script only depends on numpy + soundfile and the project's own ogg module.
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ogg import ogg_crc, OGG_MAGIC  # noqa: E402

SAMPLE_RATE = 48000


def synth_signal(seconds: float = 3.0) -> np.ndarray:
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    tone = 0.35 * np.sin(2 * math.pi * 440.0 * t)
    wobble = 0.15 * np.sin(2 * math.pi * 1.5 * t) * np.sin(2 * math.pi * 880.0 * t)
    fade = np.minimum(1.0, np.minimum(np.arange(n) / 2400, np.arange(n)[::-1] / 2400))
    return ((tone + wobble) * fade).astype(np.float32)


def encode_reference(path: Path, signal: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), signal, SAMPLE_RATE, format="OGG", subtype="OPUS")


def iter_pages(data: bytes):
    pos = 0
    while pos < len(data):
        assert data[pos : pos + 4] == OGG_MAGIC
        nseg = data[pos + 26]
        lacing = list(data[pos + 27 : pos + 27 + nseg])
        total = 27 + nseg + sum(lacing)
        yield pos, bytearray(data[pos : pos + total]), lacing
        pos += total


def make_page(serial: int, sequence: int, granule: int, flags: int, lacing: list[int], payload: bytes) -> bytes:
    header = bytearray(27 + len(lacing))
    header[0:4] = OGG_MAGIC
    header[4] = 0
    header[5] = flags
    struct.pack_into("<q", header, 6, granule)
    struct.pack_into("<I", header, 14, serial)
    struct.pack_into("<I", header, 18, sequence)
    header[26] = len(lacing)
    header[27:] = bytes(lacing)
    page = bytearray(header) + bytearray(payload)
    crc = ogg_crc(bytes(page[:22]) + b"\x00\x00\x00\x00" + bytes(page[26:]))
    struct.pack_into("<I", page, 22, crc)
    return bytes(page)


def build_cross_page_cut(data: bytes) -> tuple[bytes, int, int]:
    """Split one interior audio page so exactly one packet crosses the boundary.

    Returns (file_bytes, corrupted_page_sequence, corrupted_page_offset).
    """
    pages = list(iter_pages(data))
    # Choose the second audio page (sequence 3 in the standard encoder layout):
    # it carries many single-segment packets and is far from both stream ends.
    target = None
    for idx, (_offset, _page, lacing) in enumerate(pages):
        seq = struct.unpack_from("<I", _page, 18)[0]
        if seq >= 2 and len([v for v in lacing if v < 255]) >= 8:
            target = idx
            break
    if target is None:
        raise RuntimeError("no suitable interior audio page found")

    out = bytearray()
    next_seq = 0
    corrupted_seq: int | None = None
    corrupted_offset: int | None = None

    for idx, (_offset, page, lacing) in enumerate(pages):
        header_type = page[5]
        granule = struct.unpack_from("<q", page, 6)[0]
        serial = struct.unpack_from("<I", page, 14)[0]
        payload = bytes(page[27 + len(lacing):])

        if idx != target:
            struct.pack_into("<I", page, 18, next_seq)
            rebuilt = bytes(page[:22]) + b"\x00\x00\x00\x00" + bytes(page[26:])
            crc = ogg_crc(rebuilt)
            struct.pack_into("<I", page, 22, crc)
            out += page
            next_seq += 1
            continue

        # Locate the third packet on this page (two complete packets stay on
        # each side of the new boundary) and split its bytes in half.
        boundary_indices = [k for k, value in enumerate(lacing) if value < 255]
        cut_seg = boundary_indices[1] + 1  # sole segment of packet #3
        split_value = lacing[cut_seg]

        # Page A: packets #1..#2 untouched, then the first 255 bytes of packet
        # #3.  The trailing 255 leaves the packet open (continuation on page B).
        take = min(255, split_value - 1)
        first_lacing = lacing[:cut_seg] + [take]
        first_payload_len = sum(first_lacing)
        first_payload = payload[:first_payload_len]
        remainder = split_value - take

        # Page B (the corrupted continuation page) carries ONLY the residual
        # fragment of packet #3, ending it with lacing < 255.  Because it is
        # byte-corrupt, exactly packet #3 is tainted and dropped whole.
        second_lacing = [remainder]
        second_payload = payload[first_payload_len : first_payload_len + remainder]

        # Page C: every remaining complete packet from the original page,
        # renumbered as a fresh non-continuation page.
        rest_lacing = lacing[cut_seg + 1 :]
        rest_payload = payload[first_payload_len + remainder :]

        first_flags = header_type & ~0x04  # not EOS, not continued
        second_flags = 0x01  # continuation of the packet opened on page A
        first_page = make_page(serial, next_seq, -1, first_flags, first_lacing, first_payload)
        next_seq += 1
        corrupted_seq = next_seq
        corrupted_offset = len(out) + len(first_page)
        second_page = bytearray(
            make_page(serial, next_seq, -1, second_flags, second_lacing, second_payload)
        )
        # Corrupt one payload byte; the stored CRC now mismatches.
        second_page[27 + len(second_lacing)] ^= 0xA5
        out += first_page
        out += second_page
        next_seq += 1

        # Page C starts a fresh packet (no continuation); EOS/EOS granule move here.
        third_flags = (header_type & 0x04)
        third_page = make_page(serial, next_seq, granule, third_flags, rest_lacing, rest_payload)
        out += third_page
        next_seq += 1

    assert corrupted_seq is not None and corrupted_offset is not None
    return bytes(out), corrupted_seq, corrupted_offset


def build_second_audio_page_crc(data: bytes) -> tuple[bytes, int, int]:
    """Corrupt the *second audio page* (sequence 3) with a payload flip.

    Standard encoder layout is seq 0 = OpusHead (BOS), seq 1 = OpusTags,
    seq 2 = first audio page, seq 3 = second audio page.  The flip leaves the
    page header/granule and the packet layout intact, so every audio packet
    stays non-crossing; the page CRC fails and all packets on that page are
    discarded whole.  Good audio pages (seq 4 and the EOS page seq 5) remain
    after the bad page, producing two segments separated by the exact
    granule gap of the corrupted page.

    Returns (file_bytes, corrupted_page_sequence, corrupted_page_offset).
    """
    out = bytearray(data)
    target_offset: int | None = None
    target_seq: int | None = None
    pos = 0
    while pos < len(out):
        assert out[pos : pos + 4] == OGG_MAGIC
        nseg = out[pos + 26]
        total = 27 + nseg + sum(out[pos + 27 : pos + 27 + nseg])
        seq = struct.unpack_from("<I", out, pos + 18)[0]
        if seq == 3:
            target_offset = pos
            target_seq = seq
            nseg_here = nseg
            break
        pos += total
    if target_offset is None:
        raise RuntimeError("no page sequence 3 (second audio page) found")
    # Flip the third payload byte (inside the page's first audio packet) without
    # recomputing the CRC -> a single bad_crc defect on the whole page.
    victim = target_offset + 27 + nseg_here + 2
    out[victim] ^= 0xFF
    assert target_seq is not None and target_offset is not None
    return bytes(out), target_seq, target_offset


def main() -> int:
    good_dir = ROOT / "samples" / "good"
    bad_dir = ROOT / "samples" / "corrupted"
    good_path = good_dir / "interview_good.ogg"
    bad_path = bad_dir / "interview_cross_page_cut.ogg"
    second_crc_path = bad_dir / "interview_second_audio_page_crc.ogg"

    signal = synth_signal()
    encode_reference(good_path, signal)
    print(f"wrote {good_path.relative_to(ROOT)} ({good_path.stat().st_size} bytes)")

    original = good_path.read_bytes()
    blob, seq, offset = build_cross_page_cut(original)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(blob)
    print(
        f"wrote {bad_path.relative_to(ROOT)} ({len(blob)} bytes); "
        f"corrupted continuation page seq={seq} at file offset {offset}"
    )

    second_blob, second_seq, second_offset = build_second_audio_page_crc(original)
    second_crc_path.write_bytes(second_blob)
    print(
        f"wrote {second_crc_path.relative_to(ROOT)} ({len(second_blob)} bytes); "
        f"CRC-bad second audio page seq={second_seq} at file offset {second_offset}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
