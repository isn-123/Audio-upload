#!/usr/bin/env python3
"""Shared audio, subtitle, timeline, chapter-marker, and metadata helpers."""

import base64
import io
import json
import os
import re
import shutil
import subprocess
import wave


CONFIG_FILE = "config.json"


def load_config(config_path: str = CONFIG_FILE) -> dict:
    """Loads configuration options from config.json if available."""
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[!] Warning: Failed to parse {config_path}: {e}", flush=True)
    return {}


def format_timestamp(seconds: float) -> str:
    """Converts seconds into HH:MM:SS or MM:SS timestamp string."""
    sec = max(0, int(seconds))
    hrs = sec // 3600
    mins = (sec % 3600) // 60
    rem = sec % 60
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


def get_audio_duration(audio_path: str):
    """Returns duration of an audio file in seconds via ffprobe or WAV header."""
    if not audio_path or not os.path.exists(audio_path):
        return None
    if audio_path.lower().endswith(".wav"):
        try:
            with wave.open(audio_path, "rb") as wf:
                rate = wf.getframerate()
                if rate > 0:
                    return wf.getnframes() / float(rate)
        except Exception:
            pass
    try:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0 and res.stdout.strip():
            return float(res.stdout.strip())
    except Exception:
        pass
    return None


def extract_chapters_timeline_from_subtitles(
    subtitles: list,
    total_duration: float,
    default_ch_num=None,
    default_title: str = "",
) -> list:
    """Extracts or reconstructs chapter timeline from subtitle metadata or text headers."""
    timeline = []
    if not subtitles:
        return [{
            "number": default_ch_num or 1,
            "title": default_title or "",
            "start": 0.0,
            "end": total_duration or 0.0,
        }]

    has_ch_meta = any(s.get("chapter") is not None for s in subtitles)
    if has_ch_meta:
        cur_ch = None
        cur_title = ""
        cur_start = 0.0
        for s in subtitles:
            ch_num = s.get("chapter")
            ch_t = s.get("chapter_title", "")
            if ch_num is not None and ch_num != cur_ch:
                if cur_ch is not None:
                    clean_prev = re.sub(
                        r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+",
                        "",
                        cur_title,
                        flags=re.I,
                    ).strip()
                    if clean_prev.lower() == f"chapter {cur_ch}".lower():
                        clean_prev = ""
                    timeline.append({
                        "number": cur_ch,
                        "title": clean_prev or cur_title,
                        "start": cur_start,
                        "end": s["start"],
                    })
                cur_ch = ch_num
                cur_title = ch_t
                cur_start = s["start"]
            if cur_ch is not None and (
                not cur_title or cur_title.strip().lower() == f"chapter {cur_ch}".lower()
            ):
                cm = re.match(
                    r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)?\s*\d+\s*[:\-–—._\s]\s*(.+)$",
                    s.get("text", "").strip(),
                    re.I,
                )
                if cm:
                    cand = cm.group(1).strip()
                    if cand and len(cand) < 100:
                        cur_title = cand
        if cur_ch is not None:
            clean_last = re.sub(
                r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+",
                "",
                cur_title,
                flags=re.I,
            ).strip()
            if clean_last.lower() == f"chapter {cur_ch}".lower():
                clean_last = ""
            timeline.append({
                "number": cur_ch,
                "title": clean_last or cur_title,
                "start": cur_start,
                "end": total_duration,
            })
        if timeline:
            return timeline

    ch_pattern = re.compile(
        r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)\s*(\d+)(?:[:\-–—._\s]+(.+))?$",
        re.I,
    )
    detected = []
    for s in subtitles:
        m = ch_pattern.match(s.get("text", "").strip())
        if m:
            c_num = int(m.group(1))
            raw_t = m.group(2).strip() if m.group(2) else ""
            clean_t = re.sub(
                r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+",
                "",
                raw_t,
                flags=re.I,
            ).strip()
            detected.append({
                "number": c_num,
                "title": clean_t or raw_t,
                "start": s["start"],
            })

    if detected:
        for i, item in enumerate(detected):
            c_start = item["start"]
            c_end = detected[i + 1]["start"] if i + 1 < len(detected) else total_duration
            timeline.append({
                "number": item["number"],
                "title": item["title"],
                "start": c_start,
                "end": c_end,
            })
        return timeline

    return [{
        "number": default_ch_num or 1,
        "title": default_title or "",
        "start": 0.0,
        "end": total_duration,
    }]


def generate_srt_from_subtitles(subtitles: list, srt_path: str) -> bool:
    """Converts subtitle entries into standard .srt subtitle format."""
    def _format_srt_time(sec: float) -> str:
        sec = max(0.0, float(sec))
        total_ms = int(round(sec * 1000))
        hrs = total_ms // 3_600_000
        mins = (total_ms % 3_600_000) // 60_000
        secs = (total_ms % 60_000) // 1000
        millis = total_ms % 1000
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

    try:
        lines = []
        idx = 1
        for s in subtitles:
            txt = s.get("text", "").strip()
            if not txt:
                continue
            start_str = _format_srt_time(s.get("start", 0.0))
            end_str = _format_srt_time(s.get("end", 0.0))
            lines.append(f"{idx}\n{start_str} --> {end_str}\n{txt}\n")
            idx += 1
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[✓] Generated SRT subtitles: {os.path.basename(srt_path)}", flush=True)
        return True
    except Exception as e:
        print(f"[!] Warning generating SRT subtitles: {e}", flush=True)
        return False


def generate_lrc_from_subtitles(subtitles: list, lrc_path: str = None) -> str:
    """Generates synchronized .lrc lyrics from subtitle manifest."""
    try:
        lines = []
        for item in subtitles:
            txt = item.get("text", "").strip()
            if not txt:
                continue
            t = max(0.0, float(item.get("start", 0.0)))
            total_cs = int(round(t * 100))
            minutes = total_cs // 6000
            rem_cs = total_cs % 6000
            seconds = rem_cs / 100.0
            ts = f"[{minutes:02d}:{seconds:05.2f}]"
            lines.append(f"{ts}{txt}")
        lrc_text = "\n".join(lines)
        if lrc_path:
            with open(lrc_path, "w", encoding="utf-8") as f:
                f.write(lrc_text)
            print(f"[✓] Generated LRC synced subtitles: {os.path.basename(lrc_path)}", flush=True)
        return lrc_text
    except Exception as e:
        print(f"[!] Warning generating LRC subtitles: {e}", flush=True)
        return ""


def ensure_opus_audio(audio_path: str, bitrate: int = 64, application: str = "audio") -> str:
    """Ensures audio file is encoded in Opus format, transcoding only when necessary."""
    if not audio_path or not os.path.exists(audio_path):
        return audio_path
    if audio_path.lower().endswith(".opus"):
        return audio_path

    opus_path = os.path.splitext(audio_path)[0] + ".opus"
    print(f"[i] Encoding audio to Opus ({bitrate}k, {application}): {os.path.basename(opus_path)}...", flush=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-i",
        audio_path,
        "-ar",
        "48000",
        "-c:a",
        "libopus",
        "-b:a",
        f"{bitrate}k",
        "-vbr",
        "on",
        "-application",
        application,
        opus_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and os.path.exists(opus_path) and os.path.getsize(opus_path) > 1024:
        mb = round(os.path.getsize(opus_path) / (1024 * 1024), 2)
        print(f"[✓] Encoded Opus: {os.path.basename(opus_path)} ({mb} MB)", flush=True)
        return opus_path
    print(f"[!] Opus encoding fallback warning ({res.stderr}), retaining {os.path.basename(audio_path)}", flush=True)
    return audio_path


def stitch_audio(audio_parts: list, output_path: str, bitrate: int = 64, opus_application: str = "audio") -> bool:
    """Concatenates audio files losslessly with FFmpeg concat demuxer (-c copy) or transcode fallback."""
    if not audio_parts:
        return False
    if len(audio_parts) == 1:
        if os.path.abspath(audio_parts[0]) != os.path.abspath(output_path):
            shutil.copy2(audio_parts[0], output_path)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 1024

    print(f"\n🎵 Stitching {len(audio_parts)} audio part(s) into: {os.path.basename(output_path)}...", flush=True)
    concat_file = os.path.abspath(f"temp_audio_stitch_list_{os.getpid()}.txt")
    with open(concat_file, "w", encoding="utf-8") as f:
        for p in audio_parts:
            escaped = os.path.abspath(p).replace("'", "'\\''")
            f.write(f"file '{escaped}'\n")

    try:
        out_ext = os.path.splitext(output_path)[1].lower()
        same_ext = all(os.path.splitext(p)[1].lower() == out_ext for p in audio_parts)
        if same_ext:
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                concat_file,
                "-map",
                "0:a",
                "-map_metadata",
                "-1",
                "-c",
                "copy",
                output_path,
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(output_path) and os.path.getsize(output_path) > 1024:
                return True

        if out_ext == ".mp3":
            codec_args = ["-c:a", "libmp3lame", "-b:a", f"{bitrate}k"]
        elif out_ext == ".wav":
            codec_args = ["-c:a", "pcm_s16le"]
        else:
            codec_args = ["-ar", "48000", "-c:a", "libopus", "-b:a", f"{bitrate}k", "-vbr", "on", "-application", opus_application]

        cmd2 = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat_file,
            *codec_args,
            output_path,
        ]
        subprocess.run(cmd2, check=False)
        return os.path.exists(output_path) and os.path.getsize(output_path) > 1024
    finally:
        if os.path.exists(concat_file):
            try:
                os.remove(concat_file)
            except Exception:
                pass


def _escape_ffmetadata_value(value: str) -> str:
    """Escapes special characters (=, ;, #, \\, newline) required by FFMETADATA1."""
    s = str(value or "")
    s = s.replace("\\", "\\\\")
    s = s.replace("=", "\\=")
    s = s.replace(";", "\\;")
    s = s.replace("#", "\\#")
    s = s.replace("\n", " ")
    return s


def embed_chapters_into_audio(
    audio_path: str,
    chapters_timeline: list,
    series_title: str = "",
    compilation_title: str = "",
    author: str = "",
) -> bool:
    """
    Embeds chapter timestamp markers (titles, start/end times) and base tags into an audio file
    via FFmpeg ffmetadata using lossless stream copy (-codec copy).
    Run this BEFORE embed_cover_in_audio() so cover art & LRC tags are never stripped.
    """
    if not audio_path or not os.path.exists(audio_path) or not chapters_timeline:
        return False
    try:
        lines = [";FFMETADATA1"]
        if compilation_title:
            lines.append(f"title={_escape_ffmetadata_value(compilation_title)}")
        if author or series_title:
            lines.append(f"artist={_escape_ffmetadata_value(author or series_title)}")
        if series_title:
            lines.append(f"album={_escape_ffmetadata_value(series_title)}")
        lines.append("")

        valid_chapters = 0
        for ch in chapters_timeline:
            start_ms = int(round(float(ch.get("start", 0.0)) * 1000))
            end_ms = int(round(float(ch.get("end", 0.0)) * 1000))
            if end_ms <= start_ms:
                continue
            disp = ch.get("display_name")
            num = ch.get("number")
            raw_title = (ch.get("title") or "").strip()
            if disp:
                ch_name = disp
            elif num and raw_title:
                ch_name = raw_title if f"Chapter {num}" in raw_title else f"Chapter {num}: {raw_title}"
            elif num:
                ch_name = f"Chapter {num}"
            else:
                ch_name = raw_title or "Chapter"
            lines.append("[CHAPTER]")
            lines.append("TIMEBASE=1/1000")
            lines.append(f"START={start_ms}")
            lines.append(f"END={end_ms}")
            lines.append(f"title={_escape_ffmetadata_value(ch_name)}")
            lines.append("")
            valid_chapters += 1

        if valid_chapters == 0:
            return False

        meta_file = f"{audio_path}.{os.getpid()}.meta.txt"
        with open(meta_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        ext = os.path.splitext(audio_path)[1]
        tmp_out = f"{audio_path}.{os.getpid()}.chap.tmp{ext}"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "warning",
            "-i",
            audio_path,
            "-i",
            meta_file,
            "-map",
            "0:a",
            "-map_metadata",
            "1",
            "-map_chapters",
            "1",
            "-codec",
            "copy",
            tmp_out,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if os.path.exists(meta_file):
            try:
                os.remove(meta_file)
            except Exception:
                pass

        if res.returncode == 0 and os.path.exists(tmp_out) and os.path.getsize(tmp_out) > 1024:
            os.replace(tmp_out, audio_path)
            print(
                f"[✓] Embedded {valid_chapters} chapter marker(s) into {os.path.basename(audio_path)}",
                flush=True,
            )
            return True

        if os.path.exists(tmp_out):
            try:
                os.remove(tmp_out)
            except Exception:
                pass
        print(f"[!] Chapter embedding notice: {res.stderr}", flush=True)
        return False
    except Exception as e:
        print(f"[!] Error embedding chapters into audio: {e}", flush=True)
        return False


def _load_embeddable_cover_bytes(cover_path: str) -> tuple[bytes, str]:
    """Reads cover art for ID3/Ogg embedding, transcoding WebP to JPEG in memory if PIL is installed."""
    with open(cover_path, "rb") as f:
        data = f.read()
    low = cover_path.lower()
    if low.endswith(".png"):
        return data, "image/png"
    if low.endswith(".webp") or data[:4] == b"RIFF":
        try:
            from PIL import Image
            buf = io.BytesIO()
            Image.open(io.BytesIO(data)).convert("RGB").save(buf, "JPEG", quality=92)
            return buf.getvalue(), "image/jpeg"
        except Exception:
            return data, "image/webp"
    return data, "image/jpeg"


def embed_cover_in_audio(
    audio_path: str = None,
    cover_path: str = None,
    title: str = "",
    artist: str = "",
    album: str = "",
    track: str = "",
    subtitles_text: str = "",
    mp3_path: str = None,
    lyrics_lrc: str = "",
) -> bool:
    """
    Embeds cover art, metadata tags, synchronized LRC lyrics, and transcript into
    an Opus or MP3 file while preserving any previously embedded chapter markers.
    """
    audio_path = audio_path or mp3_path
    if not audio_path or not os.path.exists(audio_path):
        return False
    ext = os.path.splitext(audio_path)[1].lower()

    if ext == ".opus":
        try:
            from mutagen.flac import Picture
            from mutagen.oggopus import OggOpus

            audio = OggOpus(audio_path)
            if cover_path and os.path.exists(cover_path):
                cov_bytes, cov_mime = _load_embeddable_cover_bytes(cover_path)
                pic = Picture()
                pic.type = 3
                pic.mime = cov_mime
                pic.desc = "Cover"
                pic.data = cov_bytes
                audio["METADATA_BLOCK_PICTURE"] = [base64.b64encode(pic.write()).decode("ascii")]
            if title:
                audio["title"] = [title]
            if artist:
                audio["artist"] = [artist]
            if album:
                audio["album"] = [album]
            if track:
                audio["tracknumber"] = [str(track)]
            if lyrics_lrc:
                audio["lyrics"] = [lyrics_lrc]
            if subtitles_text:
                audio["description"] = [subtitles_text]
                audio["comment"] = [subtitles_text]
                audio["unsyncedlyrics"] = [subtitles_text]
            audio.save()
            print(
                f"[✓] Embedded cover art, synced lyrics & metadata into Opus: {os.path.basename(audio_path)}",
                flush=True,
            )
            return True
        except Exception as e:
            print(f"[!] Mutagen Opus tag embedding notice: {e}", flush=True)
            return False

    if ext == ".mp3":
        try:
            from mutagen.id3 import APIC, COMM, ID3, ID3NoHeaderError, TALB, TIT2, TPE1, TRCK, USLT
            from mutagen.mp3 import MP3

            try:
                audio = MP3(audio_path, ID3=ID3)
            except ID3NoHeaderError:
                audio = MP3(audio_path)
                audio.add_tags()
            if audio.tags is None:
                audio.add_tags()

            if cover_path and os.path.exists(cover_path):
                cover_data, mime = _load_embeddable_cover_bytes(cover_path)
                audio.tags.delall("APIC")
                audio.tags.add(
                    APIC(encoding=3, mime=mime, type=3, desc="Cover", data=cover_data)
                )
            if title:
                audio.tags.add(TIT2(encoding=3, text=title))
            if artist:
                audio.tags.add(TPE1(encoding=3, text=artist))
            if album:
                audio.tags.add(TALB(encoding=3, text=album))
            if track:
                audio.tags.add(TRCK(encoding=3, text=str(track)))
            if lyrics_lrc:
                audio.tags.add(USLT(encoding=3, lang="eng", desc="Lyrics", text=lyrics_lrc))
            if subtitles_text:
                audio.tags.add(USLT(encoding=3, lang="eng", desc="Novel Transcript", text=subtitles_text))
                audio.tags.add(COMM(encoding=3, lang="eng", desc="", text=subtitles_text))

            audio.save()
            print(
                f"[✓] Embedded cover art, synced lyrics & metadata into MP3: {os.path.basename(audio_path)}",
                flush=True,
            )
            return True
        except Exception as e:
            print(f"[!] Mutagen MP3 tag embedding notice: {e}", flush=True)
            if not (cover_path and os.path.exists(cover_path)):
                return False
            tmp_out = f"{audio_path}.{os.getpid()}.embedded.mp3"
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-i",
                audio_path,
                "-i",
                cover_path,
                "-map",
                "0:a",
                "-map",
                "1:0",
                "-c:a",
                "copy",
                "-c:v",
                "mjpeg",
                "-id3v2_version",
                "3",
                "-metadata:s:v",
                "title=Album cover",
                "-metadata:s:v",
                "comment=Cover (front)",
            ]
            if title:
                cmd.extend(["-metadata", f"title={title}"])
            if artist:
                cmd.extend(["-metadata", f"artist={artist}"])
            if album:
                cmd.extend(["-metadata", f"album={album}"])
            cmd.append(tmp_out)
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and os.path.exists(tmp_out):
                os.replace(tmp_out, audio_path)
                return True
            if os.path.exists(tmp_out):
                try:
                    os.remove(tmp_out)
                except Exception:
                    pass
            return False

    return False
