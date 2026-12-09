"""Salvage engine: turn a possibly damaged Ogg Opus upload into safe audio segments.

Pipeline
--------
1. Parse every Ogg page, classifying each as good/bad with offset-anchored defects.
2. Reassemble packets; anything touching a bad page, a gap, or EOF is tainted
   and discarded *whole* (so cross-gap packets never get spliced).
3. Validate the Opus identification header.  Header damage rejects the upload.
4. Anchor every retained packet in original-recording sample coordinates using the
   original granule positions.  Granule positions live on the *raw decoder*
   timeline (the Opus encoder lead-in is still counted); the coordinate system
   of the manifest subtracts the OpusHead pre-skip so sample 0 is the first
   playable sample.  A run's interval is taken from its granule anchors (never
   from the decoder's trailing padding), and the rendered PCM is windowed to
   exactly that interval -- the leading pre-skip/reserved samples of a
   stream-start run are dropped and decoder tail beyond the anchored end is
   trimmed.
5. Group retained packets into contiguous runs (segments separated by drops).
6. Decode each run by rebuilding a valid single-stream Ogg file with
   pre-skip 0, window the decoder output to the anchored interval, and produce
   exact-length 16-bit PCM WAV.
"""

from __future__ import annotations

import os
import struct
import subprocess
from dataclasses import dataclass, field

import numpy as np

from . import opus as opus_mod
from .ogg import (
    OggPage,
    Packet,
    build_ogg_stream,
    parse_pages,
    reassemble_packets,
    Defect,
)

SAMPLE_RATE = opus_mod.SAMPLE_RATE
FFMPEG_BIN = os.environ.get("SALVAGE_FFMPEG", "ffmpeg")


class HeaderRejected(Exception):
    """Raised when the Opus identification header is missing or damaged."""

    def __init__(self, reason: str, defects: list[Defect] | None = None):
        super().__init__(reason)
        self.reason = reason
        self.defects = defects or []


@dataclass
class AudioPacketInfo:
    packet: Packet
    start_sample: int
    end_sample: int  # exclusive, in playable original coordinates (sample 0 = first playable)
    duration: int
    anchored: bool  # granule anchor used (otherwise nominal TOC duration)
    # Coordinates on the original Ogg granule timeline, which includes the
    # encoder pre-skip lead-in.  Playable coordinates are raw - pre_skip.
    raw_start: int = 0
    raw_end: int = 0  # exclusive


@dataclass
class Segment:
    index: int
    start_sample: int  # inclusive, original recording coordinates, first playable sample = 0
    end_sample: int  # exclusive
    sample_count: int
    packet_count: int
    packet_indices: list[int]
    rebuilt_ogg: bytes = field(repr=False, default=b"")
    pcm: np.ndarray | None = field(repr=False, default=None)
    # Number of leading samples to drop from the rebuilt stream's decoder
    # output before taking ``sample_count`` samples (pre-skip windowing).
    pcm_offset: int = 0


@dataclass
class SalvageReport:
    accepted: bool
    source_size: int
    serial: int | None
    channels: int | None
    pre_skip: int
    first_playable_sample: int
    defects: list[dict]
    retained_packet_count: int
    discarded_packet_count: int
    segments: list[dict]


def _run_ffmpeg(ogg_bytes: bytes, codec_args: list[str]) -> bytes:
    proc = subprocess.run(
        [
            FFMPEG_BIN,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            *codec_args,
            "pipe:1",
        ],
        input=ogg_bytes,
        capture_output=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"ffmpeg failed (exit {proc.returncode}): {detail}")
    return proc.stdout


def _decode_ogg(ogg_bytes: bytes) -> np.ndarray:
    """Decode an in-memory Ogg Opus blob to mono float32 PCM at 48 kHz."""
    raw = _run_ffmpeg(ogg_bytes, ["-f", "f32le", "-c:a", "pcm_f32le"])
    return np.frombuffer(raw, dtype="<f4").copy()


def _wav_via_ffmpeg(ogg_bytes: bytes, sample_count: int, offset: int = 0) -> bytes:
    """Render a canonical mono 16-bit PCM WAV using ffmpeg's own conversion.

    ffmpeg produces the s16 PCM (so quantization matches a direct
    ``ffmpeg -i original.ogg -c:a pcm_s16le`` run); we slice the decoder output
    to the anchored window (``offset`` + ``sample_count``) and wrap the samples
    in a fixed 44-byte WAV header, keeping the on-disk layout predictable and
    the data length exactly ``sample_count * 2``.
    """
    pcm16 = _run_ffmpeg(ogg_bytes, ["-f", "s16le", "-c:a", "pcm_s16le"])
    samples = np.frombuffer(pcm16, dtype="<i2")
    window = samples[offset : offset + sample_count]
    if len(window) != sample_count:
        raise RuntimeError(
            f"decoded {len(samples)} s16 samples at offset {offset}, "
            f"but segment needs {sample_count}"
        )
    return _wav_bytes(window.astype("<i2").tobytes(), sample_count)


def render_segment_wav(segment: "Segment") -> bytes:
    """Render one segment's cached WAV from its rebuilt Ogg and anchor window."""
    return _wav_via_ffmpeg(
        segment.rebuilt_ogg, segment.sample_count, offset=segment.pcm_offset
    )


def segment_render_key(segment: "Segment") -> str:
    """Stable cache key identifying exactly how a segment WAV was rendered."""
    import hashlib

    digest = hashlib.sha256(segment.rebuilt_ogg).hexdigest()[:16]
    return (
        f"v2-{segment.index}-{segment.start_sample}-{segment.end_sample}-"
        f"{segment.sample_count}-off{segment.pcm_offset}-{digest}"
    )


def float_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float32 [-1, 1] to clipped 16-bit little-endian PCM.

    Rounding uses round-half-away-from-zero, matching ffmpeg's default
    float->s16 conversion semantics.
    """
    clipped = np.clip(samples, -1.0, 1.0)
    positive = clipped >= 0
    scaled = np.where(positive, clipped * 32767.0, clipped * 32768.0)
    rounded = np.where(positive, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    return rounded.astype("<i2").tobytes()


def _wav_bytes(pcm16: bytes, sample_count: int) -> bytes:
    byte_rate = SAMPLE_RATE * 2
    header = b"RIFF" + struct.pack("<I", 36 + len(pcm16)) + b"WAVE"
    header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, SAMPLE_RATE, byte_rate, 2, 16)
    header += b"data" + struct.pack("<I", len(pcm16))
    out = header + pcm16
    if len(out) - 44 != sample_count * 2:
        raise RuntimeError("WAV length does not match segment sample count")
    return out


def _find_identification(packets: list[Packet]) -> tuple[Packet | None, Packet | None, list[Packet]]:
    head_pkt = tags_pkt = None
    audio: list[Packet] = []
    for pkt in packets:
        if pkt.data[:8] == opus_mod.OPUS_HEAD_MAGIC:
            head_pkt = pkt
        elif pkt.data[:8] == opus_mod.OPUS_TAGS_MAGIC:
            tags_pkt = pkt
        else:
            audio.append(pkt)
    return head_pkt, tags_pkt, audio


def salvage(data: bytes) -> tuple[SalvageReport, list[Segment], bytes | None, bytes | None]:
    """Analyse one upload. Returns (report, segments, opus_head, opus_tags)."""
    pages, defects = parse_pages(data)
    packets, defects = reassemble_packets(pages, defects)

    # Pages belonging to other logical bitstreams (wrong serial) are not audio
    # we may trust as part of *the* stream; mark and ignore them.
    head_pkt, tags_pkt, audio_packets = _find_identification(packets)

    if head_pkt is None:
        raise HeaderRejected(
            "no intact Opus identification header (OpusHead) found; refusing the upload",
            defects,
        )
    if head_pkt.tainted or not head_pkt.complete:
        reasons = "; ".join(head_pkt.taint_reasons) or "header packet incomplete"
        raise HeaderRejected(f"Opus identification header is damaged ({reasons})", defects)

    try:
        head = opus_mod.parse_opus_head(head_pkt.data)
    except opus_mod.OpusError as exc:
        raise HeaderRejected(f"invalid OpusHead: {exc}", defects) from exc
    if not head.is_mono:
        raise HeaderRejected(
            f"only mono streams are accepted, header declares {head.channels} channel(s)",
            defects,
        )

    serial = _serial_of_header_page(pages, head_pkt)

    if serial is not None:
        for page in pages:
            if page.serial != serial and not any(
                d.type == "foreign_logical_stream" for d in page.defects
            ):
                defect = Defect(
                    "foreign_logical_stream",
                    page.offset,
                    f"page serial 0x{page.serial:08x} differs from OpusHead serial "
                    f"0x{serial:08x}; page ignored",
                    page.sequence,
                )
                page.defects.append(defect)
                defects.append(defect)

    # Build page lookup by sequence number (all retained pages use one serial).
    page_by_seq: dict[int, OggPage] = {p.sequence: p for p in pages if serial is None or p.serial == serial}

    # Discard tainted packets whole.  Also drop structurally invalid ones.
    retained: list[Packet] = []
    discarded = 0
    for pkt in audio_packets:
        if serial is not None and pkt.page_span:
            owning = [page_by_seq.get(s) for s in pkt.page_span]
            if any(pg is not None and pg.serial != serial for pg in owning):
                pkt.add_taint("packet spans a foreign logical stream page")
        if pkt.tainted or not pkt.complete:
            discarded += 1
            continue
        if not opus_mod.structurally_valid(pkt.data):
            discarded += 1
            defects.append(
                Defect(
                    "invalid_opus_packet",
                    pkt.start_offset,
                    f"audio packet {pkt.index} fails Opus structural checks; discarded",
                    pkt.completes_on_page,
                )
            )
            continue
        retained.append(pkt)

    # Anchor packets in original-recording sample coordinates.
    infos = _anchor_packets(retained, page_by_seq, head.pre_skip)

    # A perfectly intact recording is decoded straight from the original bytes.
    # Its PCM is therefore identical to `ffmpeg -i original.ogg` by construction.
    intact = (
        discarded == 0
        and not defects
        and bool(infos)
        and infos[0].packet.index == min(p.index for p in audio_packets)
        and infos[-1].packet.index == max(p.index for p in audio_packets)
    )

    # Group into contiguous runs; any index gap (dropped packet) splits them.
    segments = _group_segments(
        infos, head, tags_pkt.data if tags_pkt else b"",
        original=data if intact else None,
    )

    report = SalvageReport(
        accepted=True,
        source_size=len(data),
        serial=serial,
        channels=head.channels,
        pre_skip=head.pre_skip,
        first_playable_sample=head.pre_skip,
        defects=[d.to_dict() for d in defects],
        retained_packet_count=len(retained),
        discarded_packet_count=discarded,
        segments=[
            {
                "index": seg.index,
                "start_sample": seg.start_sample,
                "end_sample": seg.end_sample,
                "sample_count": seg.sample_count,
                "packet_count": seg.packet_count,
                "packet_indices": seg.packet_indices,
            }
            for seg in segments
        ],
    )
    return report, segments, head.raw, tags_pkt.data if tags_pkt else None


def _serial_of_header_page(pages: list[OggPage], head_pkt: Packet) -> int | None:
    for seq in head_pkt.page_span:
        for page in pages:
            if page.sequence == seq:
                return page.serial
    return None


def _anchor_packets(
    packets: list[Packet], page_by_seq: dict[int, OggPage], pre_skip: int
) -> list[AudioPacketInfo]:
    """Locate retained packets in *original recording* sample coordinates.

    Two coordinate systems are involved:

    * **Raw granule timeline** -- the Ogg page granule positions count decoded
      48 kHz samples from the first audio packet, including the encoder
      lead-in that OpusHead's ``pre_skip`` tells players to discard.  A good
      page's granule is the raw-timeline end of the last packet completed on
      that page.
    * **Playable coordinates** -- the manifest convention, sample 0 being the
      first playable sample after the pre-skip (``playable = raw - pre_skip``,
      clamped at 0 for the stream's first run).

    Packets sharing a completing page are laid backwards from that page's
    granule using their nominal TOC durations, so a dropped group at a defect
    leaves a genuine gap between runs instead of being compressed out.  When a
    page carries no trustworthy granule (e.g. the synthetic cross-page sample
    uses ``-1``), the group falls back to a forward nominal cursor.
    """
    if not packets:
        return []

    nominal = [opus_mod.packet_nominal_samples(p.data) for p in packets]

    infos: list[AudioPacketInfo] = []
    i = 0
    fallback_cursor = 0  # raw cursor used only by unanchored page groups
    while i < len(packets):
        j = i
        end_seq = packets[i].completes_on_page
        while j + 1 < len(packets) and packets[j + 1].completes_on_page == end_seq:
            j += 1

        end_page = page_by_seq.get(end_seq)
        anchored = bool(end_page is not None and end_page.good and end_page.granule >= 0)
        if anchored:
            # Backward layout from the page granule: the last packet's raw end
            # is exactly the page granule; earlier packets follow nominal
            # durations.  Run boundaries only ever use a run's first packet
            # start (its own page anchor) and its last packet's end (the final
            # page granule), so a trimmed final frame inside the last page
            # cannot shift a segment boundary.
            bounds_rev: list[tuple[int, int]] = []
            cursor = end_page.granule
            for k in range(j, i - 1, -1):
                p_end = cursor
                p_start = cursor - nominal[k]
                bounds_rev.append((p_start, p_end))
                cursor = p_start
            bounds = bounds_rev[::-1]
            for k in range(i, j + 1):
                raw_start, raw_end = bounds[k - i]
                infos.append(
                    AudioPacketInfo(
                        packet=packets[k],
                        start_sample=0,
                        end_sample=0,
                        duration=nominal[k],
                        anchored=True,
                        raw_start=raw_start,
                        raw_end=raw_end,
                    )
                )
            fallback_cursor = end_page.granule
        else:
            cursor = fallback_cursor
            for k in range(i, j + 1):
                raw_start = cursor
                raw_end = cursor + nominal[k]
                infos.append(
                    AudioPacketInfo(
                        packet=packets[k],
                        start_sample=0,
                        end_sample=0,
                        duration=nominal[k],
                        anchored=False,
                        raw_start=raw_start,
                        raw_end=raw_end,
                    )
                )
                cursor = raw_end
            fallback_cursor = cursor
        i = j + 1

    # Convert raw granule positions into the manifest's playable coordinate
    # system (pre-skip removed).  The stream-start run may begin inside the
    # reserved lead-in; its manifest start is clamped to 0 and the matching
    # reserved samples are dropped from the rendered WAV via pcm_offset.
    for info in infos:
        info.start_sample = max(0, info.raw_start - pre_skip)
        info.end_sample = max(info.start_sample, info.raw_end - pre_skip)
    return infos


def _group_segments(
    infos: list[AudioPacketInfo],
    head: opus_mod.OpusHead,
    tags: bytes,
    original: bytes | None = None,
) -> list[Segment]:
    segments: list[Segment] = []
    if not infos:
        return segments

    runs: list[list[AudioPacketInfo]] = []
    current: list[AudioPacketInfo] = [infos[0]]
    for prev, info in zip(infos, infos[1:]):
        if info.packet.index == prev.packet.index + 1:
            current.append(info)
        else:
            runs.append(current)
            current = [info]
    runs.append(current)

    for seg_idx, run in enumerate(runs):
        start_sample = run[0].start_sample
        anchored_end = run[-1].end_sample

        if original is not None and seg_idx == 0 and len(runs) == 1:
            # Intact whole recording: decode the original directly so the PCM
            # matches a plain `ffmpeg -i` on the uploaded file sample-for-sample.
            # ffmpeg applies the OpusHead pre-skip and the final granule trim,
            # so the decoder output already spans exactly [0, len(pcm)).
            rebuilt = original
            pcm = _decode_ogg(rebuilt)
            sample_count = len(pcm)
            segments.append(
                Segment(
                    index=seg_idx,
                    start_sample=0,
                    end_sample=sample_count,
                    sample_count=sample_count,
                    packet_count=len(run),
                    packet_indices=[i.packet.index for i in run],
                    rebuilt_ogg=rebuilt,
                    pcm=pcm,
                    pcm_offset=0,
                )
            )
            continue

        audio_pkts = [(i.packet.data, i.duration) for i in run]
        # A salvage run is rebuilt as a fresh stream with pre-skip 0, so the
        # decoder output's first sample is the run's first packet at its raw
        # granule coordinate ``raw_start``.  Audio packet bytes are kept
        # verbatim; only container bookkeeping is regenerated.
        rebuilt = build_ogg_stream(
            head.raw, tags, audio_pkts, serial=(seg_idx + 1) & 0x7FFFFFFF, pre_skip=0
        )
        raw_pcm = _decode_ogg(rebuilt)

        raw_start = run[0].raw_start
        raw_end = run[-1].raw_end
        # Samples to drop at the front of the rebuilt decode: the encoder
        # pre-skip lead-in when this run begins at the stream's raw origin.
        offset = max(0, head.pre_skip - raw_start)
        # The anchored playable interval length equals the raw run span minus
        # that front window.  Trim decoder tail (flush/padding beyond the
        # original page granule) so the WAV never runs past the recording end.
        wanted = anchored_end - start_sample
        available = len(raw_pcm) - offset
        if available <= 0:
            raise RuntimeError(
                f"segment {seg_idx}: rebuilt decode has {len(raw_pcm)} samples, "
                f"cannot window offset {offset}"
            )
        sample_count = max(0, min(wanted, available))
        pcm = raw_pcm[offset : offset + sample_count].copy()
        end_sample = start_sample + sample_count

        segments.append(
            Segment(
                index=seg_idx,
                start_sample=start_sample,
                end_sample=end_sample,
                sample_count=sample_count,
                packet_count=len(run),
                packet_indices=[i.packet.index for i in run],
                rebuilt_ogg=rebuilt,
                pcm=pcm,
                pcm_offset=offset,
            )
        )
    return segments
