#!/usr/bin/env python3
"""
Studio Audio Conditioning, Mastering, Validation & Alignment Engine.
- Validates TTS responses (header checks, non-silent RMS, minimum duration).
- Trims leading/trailing dead air cleanly without clipping internal pauses.
- Adds micro anti-click edge fades and deterministic structural silence pauses.
- Performs two-pass EBU R128 loudness normalization + subtle vocal compression/EQ.
- Encodes once from lossless 48 kHz PCM WAV to final Opus/MP3/WAV (zero double-lossy transcoding).
- Computes exact chunk-anchored sentence subtitle timings with optional Whisper forced alignment.
"""

import array
import io
import json
import math
import os
import random
import re
import shutil
import subprocess
import wave

from audio_utils import get_audio_duration


def validate_audio_bytes(audio_bytes: bytes, expected_format: str, word_count: int = 0) -> tuple[bool, str, float]:
    """
    Validates raw TTS response bytes to detect empty responses, HTML/JSON errors,
    or truncated/silent audio before writing to cache.
    Returns: (is_valid, reason, estimated_duration_sec)
    """
    if not audio_bytes or len(audio_bytes) < 64:
        return False, "Audio payload empty or too small (<64 bytes)", 0.0

    head_lower = audio_bytes[:64].lstrip().lower()
    if head_lower.startswith((b"<!doctype", b"<html", b"{", b"[", b"error")):
        return False, "Response appears to be HTML/JSON/text error instead of audio", 0.0

    fmt = (expected_format or "wav").lower().strip()
    dur = 0.0

    if fmt == "wav":
        if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
            return False, "Invalid WAV RIFF/WAVE header", 0.0
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                rate = wf.getframerate()
                frames = wf.getnframes()
                sampwidth = wf.getsampwidth()
                if rate <= 0 or frames <= 0:
                    return False, "WAV has zero frames or invalid sample rate", 0.0
                dur = frames / float(rate)

                # Check RMS energy on 16-bit PCM to ensure audio is not dead zero silence
                if sampwidth == 2:
                    raw = wf.readframes(min(frames, rate * 10))
                    samples = array.array("h")
                    samples.frombytes(raw)
                    if samples:
                        step = max(1, len(samples) // 4000)
                        sampled = samples[::step]
                        rms = math.sqrt(sum(s * s for s in sampled) / len(sampled))
                        if rms < 1.0:
                            return False, "WAV audio is completely silent (RMS ~0)", dur
        except Exception as exc:
            return False, f"Unreadable WAV structure: {exc}", 0.0
    elif fmt == "opus":
        if not audio_bytes.startswith(b"OggS"):
            return False, "Invalid Ogg/Opus header", 0.0
    elif fmt == "mp3":
        is_id3 = audio_bytes.startswith(b"ID3")
        is_sync = len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
        if not (is_id3 or is_sync):
            return False, "Invalid MP3 header", 0.0

    if dur > 0.0 and word_count >= 12 and dur < 0.45:
        return False, f"Audio duration ({dur:.2f}s) suspiciously short for {word_count} words", dur

    return True, "ok", dur


def create_silence_wav(out_wav_path: str, duration_sec: float, sample_rate: int = 48000, channels: int = 1) -> float:
    """Generates an exact-duration PCM16 silence WAV file."""
    dur = max(0.02, float(duration_sec))
    num_frames = int(round(dur * sample_rate))
    frame_bytes = b"\x00\x00" * channels
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Write in chunks to avoid huge memory buffers
        block_frames = min(num_frames, sample_rate)
        block = frame_bytes * block_frames
        remaining = num_frames
        while remaining > 0:
            take = min(remaining, block_frames)
            wf.writeframesraw(block[: take * len(frame_bytes)])
            remaining -= take
    return num_frames / float(sample_rate)


def create_comfort_noise_wav(
    out_wav_path: str,
    duration_sec: float,
    sample_rate: int = 48000,
    channels: int = 1,
    floor_db: float = -64.0,
) -> float:
    """
    Generates an ultra-quiet studio room-tone PCM16 WAV clip (-64 dBFS default)
    so structural transitions never drop to unnatural mathematical 0.000 dead air.
    """
    dur = max(0.02, float(duration_sec))
    num_frames = int(round(dur * sample_rate))
    amp = max(1, min(32, int(round(32767.0 * (10.0 ** (floor_db / 20.0))))))
    rng = random.Random(42)
    b0 = 0.0
    samples = array.array("h")
    for _ in range(num_frames * channels):
        w = rng.uniform(-1.0, 1.0)
        b0 = 0.85 * b0 + 0.15 * w
        samples.append(max(-amp, min(amp, int(round(b0 * amp)))))
    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return num_frames / float(sample_rate)


def measure_wav_speech_rms_db(wav_path: str, silence_floor_db: float = -52.0) -> float | None:
    """Measures active speech RMS in dBFS from a 16-bit PCM WAV file."""
    try:
        with wave.open(wav_path, "rb") as wf:
            if wf.getsampwidth() != 2 or wf.getnframes() <= 0:
                return None
            raw = wf.readframes(wf.getnframes())
        samples = array.array("h")
        samples.frombytes(raw)
        if not samples:
            return None
        floor_amp = 32767.0 * (10.0 ** (silence_floor_db / 20.0))
        sq_sum = 0.0
        voiced = 0
        step = max(1, len(samples) // 60000)
        for s in samples[::step]:
            if abs(s) >= floor_amp:
                sq_sum += float(s) * float(s)
                voiced += 1
        if voiced < 16:
            return None
        rms = math.sqrt(sq_sum / voiced)
        if rms <= 0.0:
            return None
        return 20.0 * math.log10(rms / 32767.0)
    except Exception:
        return None


def _apply_gain_to_wav_inplace(wav_path: str, gain_db: float, max_peak_db: float = -1.5) -> None:
    """Applies smooth linear gain in dB to PCM16 WAV without clipping."""
    if abs(gain_db) < 0.15:
        return
    try:
        with wave.open(wav_path, "rb") as wf:
            params = wf.getparams()
            if params.sampwidth != 2 or params.nframes <= 0:
                return
            raw = wf.readframes(params.nframes)
        samples = array.array("h")
        samples.frombytes(raw)
        if not samples:
            return
        lin_gain = 10.0 ** (gain_db / 20.0)
        peak = max((abs(s) for s in samples), default=1)
        max_allowed = 32767.0 * (10.0 ** (max_peak_db / 20.0))
        if peak * lin_gain > max_allowed and peak > 0:
            lin_gain = max_allowed / float(peak)
        if abs(lin_gain - 1.0) < 0.02:
            return
        scaled = array.array("h", (max(-32767, min(32767, int(round(s * lin_gain)))) for s in samples))
        with wave.open(wav_path, "wb") as wf:
            wf.setparams(params)
            wf.writeframes(scaled.tobytes())
    except Exception:
        pass


def balance_wav_chunks_rms(wav_paths: list[str], is_title_flags: list[bool] = None, max_shift_db: float = 4.5) -> float | None:
    """
    Balances RMS speech loudness across consecutive TTS chunks toward their median level
    so multi-chunk narration sounds like one continuous recording session.
    """
    measured = []
    for idx, p in enumerate(wav_paths):
        is_title = bool(is_title_flags[idx]) if is_title_flags and idx < len(is_title_flags) else False
        if not is_title and os.path.exists(p):
            db = measure_wav_speech_rms_db(p)
            if db is not None:
                measured.append((idx, db))
    if len(measured) < 2:
        return measured[0][1] if measured else None
    sorted_dbs = sorted(db for _, db in measured)
    mid = len(sorted_dbs) // 2
    if len(sorted_dbs) % 2 == 0:
        median_db = (sorted_dbs[mid - 1] + sorted_dbs[mid]) / 2.0
    else:
        median_db = sorted_dbs[mid]
    for idx, db in measured:
        delta = max(-max_shift_db, min(max_shift_db, median_db - db))
        _apply_gain_to_wav_inplace(wav_paths[idx], delta)
    return median_db


def _read_wav_pcm16(path: str) -> tuple[array.array, int, int]:
    with wave.open(path, "rb") as wf:
        ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV, got {sw * 8}-bit in {path}")
    arr = array.array("h")
    arr.frombytes(raw)
    return arr, ch, sr


def join_wav_segments_smoothly(
    segments: list[dict],
    out_wav_path: str,
    sample_rate: int = 48000,
    channels: int = 1,
) -> dict[int, tuple[float, float]]:
    """
    Concatenates PCM16 WAV segments with sample-accurate cosine crossfade overlaps
    where `crossfade_ms > 0`, eliminating audible hard cuts and digital clicks.
    Each segment dict has:
      - `path`: WAV file path
      - `key`: optional int index to record `(start_sec, end_sec)` in returned timings
      - `crossfade_ms`: float ms to crossfade with the *previous* segment (default 0.0)
    Returns `{key: (start_sec, end_sec)}`.
    """
    out_samples = array.array("h")
    timings = {}

    for seg in segments:
        arr, seg_ch, seg_sr = _read_wav_pcm16(seg["path"])
        if seg_ch != channels or seg_sr != sample_rate:
            # Should already match conditioned params, fail gracefully by updating target rate
            sample_rate = seg_sr
            channels = seg_ch
        cf_ms = max(0.0, float(seg.get("crossfade_ms", 0.0)))
        cf_frames = int(round((cf_ms / 1000.0) * sample_rate)) if cf_ms > 0 else 0
        prev_frames = len(out_samples) // channels
        seg_frames = len(arr) // channels
        overlap = min(cf_frames, prev_frames // 3, seg_frames // 3)

        if overlap >= 16:
            tail_start = len(out_samples) - (overlap * channels)
            for f_idx in range(overlap):
                t = (f_idx + 0.5) / float(overlap)
                # Equal-power raised-cosine fade curve
                w_in = math.sin(0.5 * math.pi * t)
                w_out = math.cos(0.5 * math.pi * t)
                for c in range(channels):
                    o_i = tail_start + f_idx * channels + c
                    n_i = f_idx * channels + c
                    mixed = int(round(out_samples[o_i] * w_out + arr[n_i] * w_in))
                    out_samples[o_i] = max(-32767, min(32767, mixed))
            start_frame = prev_frames - overlap
            out_samples.extend(arr[overlap * channels :])
        else:
            start_frame = prev_frames
            out_samples.extend(arr)

        end_frame = len(out_samples) // channels
        if "key" in seg and seg["key"] is not None:
            timings[seg["key"]] = (start_frame / float(sample_rate), end_frame / float(sample_rate))

    with wave.open(out_wav_path, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(out_samples.tobytes())

    return timings


def condition_chunk_wav(
    raw_audio_path: str,
    out_wav_path: str,
    sample_rate: int = 48000,
    channels: int = 1,
    trim_silence: bool = True,
    fade_ms: float = 4.0,
) -> float:
    """
    Normalizes sample rate/channels to uniform 48kHz PCM WAV, gently trims only
    deep dead silence (-60dB) while keeping natural vocal breath tails intact,
    and applies subtle anti-click edge envelopes.
    Returns exact conditioned duration in seconds.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_wav_path)), exist_ok=True)
    tmp_trim = f"{out_wav_path}.{os.getpid()}.trim.wav"

    base_filters = [f"aresample={sample_rate}"]
    if trim_silence:
        # Gently trim only true dead silence (-60dB) so natural breath tails & vocal decay stay intact
        trim_filter = (
            "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-60dB,"
            "areverse,"
            "silenceremove=start_periods=1:start_duration=0.04:start_threshold=-60dB,"
            "areverse"
        )
        filters = base_filters + [trim_filter]
    else:
        filters = base_filters

    cmd_trim = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        raw_audio_path,
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-af",
        ",".join(filters),
        "-c:a",
        "pcm_s16le",
        tmp_trim,
    ]
    res = subprocess.run(cmd_trim, capture_output=True, text=True)
    dur = get_audio_duration(tmp_trim) if res.returncode == 0 else None

    # Fallback without silence trimming if trimming failed or stripped too aggressively
    if not dur or dur < 0.12:
        cmd_plain = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            raw_audio_path,
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            tmp_trim,
        ]
        subprocess.run(cmd_plain, check=True, capture_output=True, text=True)
        dur = get_audio_duration(tmp_trim) or 0.0

    # Apply subtle anti-click micro-fades at start and end boundaries
    fade_sec = min(max(fade_ms, 0.0) / 1000.0, dur * 0.15)
    if fade_sec >= 0.002 and dur > 0.05:
        fade_out_start = max(0.0, dur - fade_sec)
        fade_filter = f"afade=t=in:ss=0:d={fade_sec:.4f},afade=t=out:st={fade_out_start:.4f}:d={fade_sec:.4f}"
        cmd_fade = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            tmp_trim,
            "-af",
            fade_filter,
            "-c:a",
            "pcm_s16le",
            out_wav_path,
        ]
        r_fade = subprocess.run(cmd_fade, capture_output=True, text=True)
        if r_fade.returncode == 0 and os.path.exists(out_wav_path):
            try:
                os.remove(tmp_trim)
            except Exception:
                pass
            return get_audio_duration(out_wav_path) or dur

    shutil.move(tmp_trim, out_wav_path)
    return dur


def _measure_loudnorm_stats(input_path: str, target_i: float, target_tp: float, target_lra: float, pre_chain: str):
    """Runs FFmpeg loudnorm Pass 1 analysis and extracts JSON loudness metrics."""
    filter_expr = (
        f"{pre_chain},"
        f"loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:print_format=json"
    )
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-i",
        input_path,
        "-af",
        filter_expr,
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    stderr = res.stderr or ""
    match = re.search(r"\{\s*\"input_i\"\s*:.*?\}", stderr, re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except Exception:
        return None


def master_voice_wav(
    input_wav_path: str,
    output_wav_path: str,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    sample_rate: int = 48000,
) -> bool:
    """
    Applies broadcast-grade audiobook mastering:
    1. Sub-bass rumble filter (highpass=f=75)
    2. Gentle dynamic vocal compressor (keeps whispers audible, tames shouts)
    3. Two-pass linear EBU R128 loudness normalization (-16 LUFS, -1.5 dBTP)
    """
    pre_chain = (
        "highpass=f=75,"
        "acompressor=threshold=-20dB:ratio=2.2:attack=15:release=180:makeup=1.5dB"
    )
    stats = _measure_loudnorm_stats(input_wav_path, target_lufs, target_tp, target_lra, pre_chain)

    if stats and all(k in stats for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")):
        # Note: if input is pure silence (-inf), fall back to single-pass
        if str(stats["input_i"]).lower() != "-inf":
            loudnorm_filter = (
                f"loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:"
                f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                f"offset={stats['target_offset']}:linear=true:print_format=summary"
            )
            full_filter = f"{pre_chain},{loudnorm_filter}"
        else:
            full_filter = f"{pre_chain},loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
    else:
        full_filter = f"{pre_chain},loudnorm=I={target_lufs:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        input_wav_path,
        "-af",
        full_filter,
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        output_wav_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and os.path.exists(output_wav_path) and os.path.getsize(output_wav_path) > 512


def encode_final_audio(
    input_wav_path: str,
    output_path: str,
    audio_format: str = "opus",
    bitrate: int = 64,
    opus_application: str = "audio",
    sample_rate: int = 48000,
    metadata: dict = None,
) -> bool:
    """Single-pass encode from mastered lossless PCM WAV to final target format."""
    fmt = (audio_format or "opus").lower().strip()
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-i", input_wav_path, "-map", "0:a"]

    if fmt == "opus":
        cmd.extend([
            "-ar",
            str(sample_rate),
            "-c:a",
            "libopus",
            "-b:a",
            f"{bitrate}k",
            "-vbr",
            "on",
            "-application",
            opus_application,
        ])
    elif fmt == "mp3":
        cmd.extend([
            "-c:a",
            "libmp3lame",
            "-b:a",
            f"{bitrate}k",
        ])
    else:
        cmd.extend(["-c:a", "pcm_s16le"])

    if metadata:
        for k, v in metadata.items():
            if v:
                cmd.extend(["-metadata", f"{k}={v}"])

    cmd.append(output_path)
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 512


def assemble_and_master_chapter(
    chunk_items: list,
    cache_dir: str,
    output_path: str,
    audio_format: str = "opus",
    bitrate: int = 64,
    opus_application: str = "audio",
    master_audio: bool = True,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    sample_rate: int = 48000,
    title_pause_sec: float = 0.65,
    paragraph_pause_sec: float = 0.14,
    scene_pause_sec: float = 0.90,
    chunk_crossfade_ms: float = 28.0,
    normalize_chunk_rms: bool = True,
    ambient_audio: str = "none",
    ambient_volume: float = 0.0,
    metadata: dict = None,
) -> list:
    """
    Conditions all chunk audio files, balances inter-chunk speech RMS so consecutive
    generations share consistent vocal energy, joins narrative chunks with smooth
    equal-power crossfades & natural room-tone breath transitions (eliminating stop/start
    dead-air artifacts), masters loudness/dynamics, and performs one clean final encode.

    `chunk_items`: list of dicts with keys:
        - `path`: raw audio file path
        - `is_title`: bool
        - `scene_break_after`: bool
    Returns list of `(chunk_start_sec, chunk_end_sec)` matching `chunk_items` exactly.
    """
    conditioned_dir = os.path.join(cache_dir, "conditioned")
    os.makedirs(conditioned_dir, exist_ok=True)

    # Create subtle room-tone transition clips instead of harsh 0.000 dead-air cuts
    sil_title = os.path.join(conditioned_dir, "sil_title.wav")
    sil_para = os.path.join(conditioned_dir, "sil_para.wav")
    sil_scene = os.path.join(conditioned_dir, "sil_scene.wav")
    gap_fn = create_comfort_noise_wav if master_audio else create_silence_wav
    dur_sil_title = gap_fn(sil_title, title_pause_sec, sample_rate=sample_rate) if title_pause_sec > 0.01 else 0.0
    dur_sil_para = gap_fn(sil_para, paragraph_pause_sec, sample_rate=sample_rate) if paragraph_pause_sec > 0.01 else 0.0
    dur_sil_scene = gap_fn(sil_scene, scene_pause_sec, sample_rate=sample_rate) if scene_pause_sec > 0.01 else 0.0

    cond_paths = []
    is_title_flags = []
    edge_fade = 4.0 if (master_audio and chunk_crossfade_ms > 0) else (8.0 if master_audio else 0.0)
    for idx, item in enumerate(chunk_items):
        raw_p = item["path"]
        cond_p = os.path.join(conditioned_dir, f"cond_{idx:03d}.wav")
        condition_chunk_wav(
            raw_p,
            cond_p,
            sample_rate=sample_rate,
            channels=1,
            trim_silence=master_audio,
            fade_ms=edge_fade,
        )
        cond_paths.append(cond_p)
        is_title_flags.append(bool(item.get("is_title")))

    # Balance loudness across independent TTS chunks so volume & presence stay uniform
    if master_audio and normalize_chunk_rms and len(cond_paths) > 1:
        balance_wav_chunks_rms(cond_paths, is_title_flags=is_title_flags)

    # Build smooth segment plan
    join_plan = []
    for idx, item in enumerate(chunk_items):
        prev_was_continuous = (
            idx > 0
            and not chunk_items[idx - 1].get("scene_break_after")
            and not chunk_items[idx - 1].get("is_title")
            and dur_sil_para <= 0.01
        )
        cf_chunk = float(chunk_crossfade_ms) if (master_audio and prev_was_continuous) else 0.0
        join_plan.append({
            "path": cond_paths[idx],
            "key": idx,
            "crossfade_ms": cf_chunk if cf_chunk > 0 else (min(14.0, float(chunk_crossfade_ms) * 0.5) if (master_audio and idx > 0 and not chunk_items[idx - 1].get("is_title") and not chunk_items[idx - 1].get("scene_break_after")) else 0.0),
        })

        if idx < len(chunk_items) - 1:
            if item.get("scene_break_after") and dur_sil_scene > 0:
                join_plan.append({"path": sil_scene, "key": None, "crossfade_ms": 0.0})
            elif item.get("is_title") and dur_sil_title > 0:
                join_plan.append({"path": sil_title, "key": None, "crossfade_ms": 0.0})
            elif dur_sil_para > 0.01:
                bridge_cf = min(14.0, float(chunk_crossfade_ms) * 0.5) if master_audio else 0.0
                join_plan.append({"path": sil_para, "key": None, "crossfade_ms": bridge_cf})

    assembled_wav = os.path.join(conditioned_dir, "assembled_voice.wav")
    try:
        timings_map = join_wav_segments_smoothly(
            join_plan,
            assembled_wav,
            sample_rate=sample_rate,
            channels=1,
        )
        chunk_timings = [timings_map[i] for i in range(len(chunk_items))]
    except Exception:
        # Fallback to FFmpeg concat if non-PCM16 WAVs appear
        concat_list_path = os.path.join(conditioned_dir, "wav_concat.txt")
        with open(concat_list_path, "w", encoding="utf-8") as f:
            for seg in join_plan:
                escaped = os.path.abspath(seg["path"]).replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                "-f", "concat", "-safe", "0", "-i", concat_list_path, "-c", "copy", assembled_wav,
            ],
            check=True,
        )
        chunk_timings = []
        cursor = 0.0
        for seg in join_plan:
            d = get_audio_duration(seg["path"]) or 0.0
            if seg["key"] is not None:
                chunk_timings.append((cursor, cursor + d))
            cursor += d

    mastered_wav = os.path.join(conditioned_dir, "mastered_voice.wav")
    if master_audio and master_voice_wav(
        assembled_wav,
        mastered_wav,
        target_lufs=target_lufs,
        target_tp=target_tp,
        target_lra=target_lra,
        sample_rate=sample_rate,
    ):
        voice_for_encode = mastered_wav
    else:
        voice_for_encode = assembled_wav

    # Optional ambient mixing (only when explicitly enabled)
    if ambient_audio and ambient_audio.lower() != "none" and float(ambient_volume or 0.0) > 0:
        try:
            from ambient_mixer import mix_voice_with_ambient

            mixed_wav = os.path.join(conditioned_dir, "mixed_voice.wav")
            res_p = mix_voice_with_ambient(
                voice_for_encode,
                mixed_wav,
                ambient_type=ambient_audio,
                volume=float(ambient_volume),
            )
            if res_p and os.path.exists(res_p):
                voice_for_encode = res_p
        except Exception as amb_err:
            print(f"[!] Ambient mixing skipped: {amb_err}", flush=True)

    # Single-pass encode from mastered lossless WAV to target format
    ok = encode_final_audio(
        voice_for_encode,
        output_path,
        audio_format=audio_format,
        bitrate=bitrate,
        opus_application=opus_application,
        sample_rate=sample_rate,
        metadata=metadata,
    )
    if not ok:
        raise RuntimeError(f"Failed encoding final audio file: {output_path}")

    return chunk_timings


def estimate_sentence_speech_weight(sentence: str) -> float:
    """
    Estimates spoken duration weight for a sentence using syllable proxies,
    punctuation pauses, dialogue cues, and number complexity.
    """
    words = sentence.split()
    if not words:
        return 0.1

    # Estimate syllables from vowel groups (~more accurate than pure char count)
    syllables = 0
    for w in words:
        clean_w = re.sub(r"[^a-zA-Z0-9]", "", w)
        if not clean_w:
            continue
        if clean_w.isdigit():
            syllables += max(1, len(clean_w) * 2)
        else:
            groups = len(re.findall(r"[aeiouyAEIOUY]+", clean_w))
            syllables += max(1, groups)

    base_weight = (syllables * 0.19) + (len(words) * 0.08)

    # Sentence-ending stops
    stops = len(re.findall(r"[.!?]+", sentence))
    base_weight += stops * 0.55

    # Ellipses & hesitation pauses
    ellipses = len(re.findall(r"\.\.\.|…", sentence))
    base_weight += ellipses * 0.35

    # Commas / semicolons / colons / dashes
    mid_pauses = len(re.findall(r"[,;:—–]", sentence))
    base_weight += mid_pauses * 0.25

    # Dialogue quote phrasing
    quotes = len(re.findall(r'["\'“”‘’]', sentence))
    if quotes >= 2:
        base_weight += 0.20

    return max(0.35, base_weight)


def build_sentence_subtitles(chunk_sentence_lists: list, chunk_timings: list) -> list:
    """
    Builds sentence-level subtitle entries anchored precisely to each chunk's
    measured WAV start/end interval, preventing cross-chunk timing drift.
    """
    subtitles = []
    for sentences, (chunk_start, chunk_end) in zip(chunk_sentence_lists, chunk_timings):
        clean_sents = [s.strip() for s in sentences if s and s.strip()]
        if not clean_sents:
            continue
        chunk_dur = max(0.05, chunk_end - chunk_start)
        weights = [estimate_sentence_speech_weight(s) for s in clean_sents]
        total_w = sum(weights) or 1.0

        offset = 0.0
        for s_text, s_w in zip(clean_sents, weights):
            s_dur = (s_w / total_w) * chunk_dur
            subtitles.append({
                "text": s_text,
                "start": round(chunk_start + offset, 3),
                "end": round(chunk_start + offset + s_dur, 3),
            })
            offset += s_dur

    return subtitles


def align_subtitles_with_whisper(audio_path: str, subtitles: list, model_name: str = "tiny") -> list:
    """
    Optional Whisper alignment: transcribes synthesized chapter audio and monotonically aligns
    100% authentic original novel sentences onto real spoken timestamps so fantasy names
    stay accurate while timing locks onto actual speech.
    """
    if not subtitles or not audio_path or not os.path.exists(audio_path):
        return subtitles
    try:
        import difflib
        import whisper
    except ImportError:
        print("[i] openai-whisper not installed; using chunk-anchored cadence subtitle timings.", flush=True)
        return subtitles

    try:
        model_dir = os.path.expanduser("~/.cache/whisper")
        os.makedirs(model_dir, exist_ok=True)
        print(f"[i] Running Whisper ({model_name}) forced alignment on {os.path.basename(audio_path)}...", flush=True)
        model = whisper.load_model(model_name, download_root=model_dir)
        result = model.transcribe(audio_path, language="en", word_timestamps=True)

        whisper_words = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []) or []:
                word_txt = re.sub(r"[^a-z0-9]", "", (w.get("word") or "").lower())
                if word_txt:
                    whisper_words.append((word_txt, float(w["start"]), float(w["end"])))

        if len(whisper_words) < 5:
            return subtitles

        # Flatten original subtitle sentences into words linked to sentence index
        orig_words = []
        sent_word_spans = []
        for s_idx, sub in enumerate(subtitles):
            tokens = [re.sub(r"[^a-z0-9]", "", t.lower()) for t in sub["text"].split()]
            tokens = [t for t in tokens if t]
            start_i = len(orig_words)
            orig_words.extend(tokens)
            end_i = len(orig_words)
            sent_word_spans.append((s_idx, start_i, end_i))

        if not orig_words:
            return subtitles

        w_tokens = [w[0] for w in whisper_words]
        matcher = difflib.SequenceMatcher(None, orig_words, w_tokens, autojunk=False)
        orig_to_time = {}
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for k in range(i2 - i1):
                    orig_to_time[i1 + k] = (whisper_words[j1 + k][1], whisper_words[j1 + k][2])
            elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
                t_start = whisper_words[j1][1]
                t_end = whisper_words[j2 - 1][2]
                span = max(0.05, t_end - t_start)
                cnt = i2 - i1
                for k in range(cnt):
                    orig_to_time[i1 + k] = (
                        t_start + (k / cnt) * span,
                        t_start + ((k + 1) / cnt) * span,
                    )

        if len(orig_to_time) < len(orig_words) * 0.25:
            return subtitles

        aligned = []
        total_dur = get_audio_duration(audio_path) or subtitles[-1]["end"]
        prev_end = 0.0
        for s_idx, st_w, en_w in sent_word_spans:
            sub = dict(subtitles[s_idx])
            times = [orig_to_time[i] for i in range(st_w, en_w) if i in orig_to_time]
            if times:
                s_start = max(prev_end, min(t[0] for t in times))
                s_end = max(s_start + 0.2, max(t[1] for t in times))
            else:
                orig_dur = max(0.25, sub["end"] - sub["start"])
                s_start = prev_end
                s_end = min(total_dur, s_start + orig_dur)
            sub["start"] = round(s_start, 3)
            sub["end"] = round(min(total_dur, s_end), 3)
            prev_end = sub["end"]
            aligned.append(sub)

        print(f"[✓] Whisper aligned {len(aligned)} sentence subtitle segments.", flush=True)
        return aligned
    except Exception as exc:
        print(f"[!] Whisper alignment notice ({exc}); keeping cadence timings.", flush=True)
        return subtitles
