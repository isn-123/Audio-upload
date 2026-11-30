#!/usr/bin/env python3
"""
Audio-Only Automated Pipeline:
Generate Mastered Audiobook -> Tag Chapters/Cover/Subtitles -> Upload to HF / Telegram / Local Output.
Supports single-chapter and multi-chapter compilations with parallel runner slicing.
"""

import argparse
import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
import zipfile

from bs4 import BeautifulSoup

from audio_utils import (
    ensure_opus_audio,
    format_timestamp,
    get_audio_duration,
    load_config,
    stitch_audio,
)
from audiobook_generator import generate_cover_image
from telegram_tracker import notify_hf_complete, notify_job_start, notify_progress, notify_telegram_complete
from telegram_uploader import (
    bundle_to_output,
    notify_patreon_ready,
    prepare_audio_metadata_and_companions,
    send_audio_bundle,
    send_telegram_file,
    send_telegram_message,
    send_telegram_photo,
)

CONFIG_FILE = "config.json"
STATE_FILE = "state.json"


def is_valid_chapter_file(filepath: str) -> bool:
    """Validates that a file is a synthesizable chapter and NOT metadata or cover artwork."""
    filename = os.path.basename(filepath)
    fname_lower = filename.lower()

    if filename.startswith("."):
        return False
    if not fname_lower.endswith((".zip", ".html", ".htm", ".txt")):
        return False

    excluded_keywords = [
        "novelinfo", "info.txt", "_info", "cover", "thumb", "poster",
        "readme", "license", "metadata", "state.json", "token", "client_secret",
    ]
    base_no_ext = os.path.splitext(fname_lower)[0]
    for kw in excluded_keywords:
        if kw in base_no_ext:
            return False

    if re.search(r"(?:chapter|episode|ch|ep|part)[-_ ]*\d+", fname_lower):
        return True
    if re.search(r"^\d+", filename) or re.search(r"\b\d{1,5}\b", filename):
        return True

    if fname_lower.endswith(".zip") and zipfile.is_zipfile(filepath):
        try:
            with zipfile.ZipFile(filepath, "r") as z:
                if any(n.lower().endswith((".html", ".htm", ".txt")) for n in z.namelist()):
                    return True
        except Exception:
            pass
    return False


def extract_chapter_info_from_filename(filename: str) -> tuple[int, str]:
    """Extracts integer chapter number and clean title from filename or inner metadata."""
    base = os.path.splitext(os.path.basename(filename))[0]
    m = re.search(r"(?:chapter|episode|ch|ep)[-_ ]*(\d+)", base, re.I)
    if m:
        ch_num = int(m.group(1))
    else:
        digit_m = re.search(r"\b(\d{1,5})\b", base)
        ch_num = int(digit_m.group(1)) if digit_m else 0

    remainder = base.split("_", 1)[1] if "_" in base else base
    remainder = re.sub(r"^\d+\s*[-_ ]+\s*", "", remainder)
    remainder = re.sub(r"^(?:Volume\s*\d+\s*)?(?:Episode|Chapter|Ch|Ep)\s*\d+\s*", "", remainder, flags=re.I)
    remainder = re.sub(r"^\d+\s*", "", remainder)
    remainder = re.sub(r"_[a-f0-9]{6,}$", "", remainder, flags=re.I)
    remainder = re.sub(r"^[-_ :]+", "", remainder).strip()

    if remainder and remainder.lower() not in (f"chapter {ch_num}".lower(), "chapter", "episode", "ch", "ep"):
        title_clean = f"Chapter {ch_num} - {remainder}" if ch_num > 0 else remainder
    else:
        title_clean = f"Chapter {ch_num}" if ch_num > 0 else base

    return ch_num, title_clean


def extract_series_title_from_chapters(chapter_files: list) -> str:
    """Detects series title from chapter ComicInfo.xml, state.json, or novel directory."""
    if chapter_files:
        first_file = chapter_files[0]
        if first_file.endswith(".zip") and zipfile.is_zipfile(first_file):
            try:
                with zipfile.ZipFile(first_file, "r") as z:
                    for entry in z.namelist():
                        if entry.endswith("ComicInfo.xml"):
                            soup = BeautifulSoup(z.read(entry), "xml")
                            s_tag = soup.find("Series")
                            if s_tag and s_tag.text.strip() and s_tag.text.strip() != "Audiobook":
                                return s_tag.text.strip()
            except Exception:
                pass

    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as sf:
                s_data = json.load(sf)
                if s_data.get("active_novel"):
                    return s_data.get("active_novel")
        except Exception:
            pass

    if os.path.exists("./novel"):
        for f in sorted(os.listdir("./novel")):
            if f.lower().endswith(".zip") and not f.startswith("."):
                return os.path.splitext(f)[0].strip()

    return "Novel Audiobook"


def run_command_live(cmd: list) -> int:
    """Executes subcommand and streams output line-by-line in real time."""
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in iter(process.stdout.readline, ""):
        print(line, end="", flush=True)
    process.stdout.close()
    return process.wait()


def dispatch_upload(
    audio_path: str,
    title: str,
    cover_path: str = None,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
    timestamps_block: str = "",
    duration_str: str = "",
    upload_target: str = "hf",
    series_title: str = "",
    chapter_range: str = "",
    package_zip: bool = False,
    runner_id: int = 1,
    batch_label: str = "",
) -> bool:
    """Dispatches generated audio bundle to Hugging Face, Telegram, or local ./output/."""
    upload_target = (upload_target or "hf").lower().strip()

    bundle_to_output(
        cover_path=cover_path,
        audio_path=audio_path,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
    )

    tg_ts_block = ""
    if timestamps_block:
        ts_lines = [l.strip() for l in timestamps_block.splitlines() if l.strip()]
        if len(ts_lines) <= 25:
            tg_ts_block = "\n".join(ts_lines)
        else:
            tg_ts_block = "\n".join(ts_lines[:20]) + f"\n... and {len(ts_lines) - 20} more chapters"

    if upload_target in ("hf", "huggingface"):
        print(f"\n[i] Dispatching audio bundle upload to Hugging Face...", flush=True)
        from hf_uploader import upload_bundle_to_hf

        if cover_path and os.path.exists(cover_path):
            send_telegram_photo(cover_path, caption=f"🎨 <b>Cover Art:</b>\n📖 {title}")

        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            try:
                folder = os.getenv("HF_FOLDER") or series_title.strip()
                bundle_res = upload_bundle_to_hf(
                    cover_path=cover_path,
                    audio_path=audio_path,
                    subtitles_path=subtitles_path,
                    srt_path=srt_path,
                    lrc_path=lrc_path,
                    timeline_path=timeline_path,
                    path_in_repo=folder,
                    series_title=series_title,
                    chapter_range=chapter_range,
                    package_as_zip=package_zip,
                )
                aud_rec = bundle_res.get("audio") or {}
                zip_rec = bundle_res.get("chapter_zip") or {}
                cov_rec = bundle_res.get("cover") or {}
                srt_rec = bundle_res.get("srt") or {}
                lrc_rec = bundle_res.get("lrc") or {}
                sub_rec = bundle_res.get("subtitles") or {}

                main_rec = aud_rec or zip_rec
                aud_dl = main_rec.get("download_url", "")
                aud_hf = main_rec.get("direct_url", "")
                aud_size = main_rec.get("size_mb", 0)
                aud_name = main_rec.get("original_name", os.path.basename(audio_path))
                cov_dl = cov_rec.get("download_url", "")
                cov_size = cov_rec.get("size_mb", 0)
                srt_dl = srt_rec.get("download_url", "")
                lrc_dl = lrc_rec.get("download_url", "")
                sub_dl = sub_rec.get("download_url", "")
                sub_size = sub_rec.get("size_mb", 0)

                aud_fmt = os.path.splitext(audio_path)[1].lstrip(".").upper() or "AUDIO"
                runner_tag = f" 🏃 <b>[Runner #{runner_id}]</b>" if runner_id else ""
                batch_tag = f" <code>({batch_label})</code>" if batch_label else ""

                msg = (
                    f"🎧 <b>Audiobook Ready on Hugging Face!</b>{runner_tag}\n\n"
                    f"📖 <b>Series:</b> {series_title}{batch_tag}\n"
                    f"🎯 <b>Chapters:</b> {chapter_range}\n"
                )
                if duration_str:
                    msg += f"⏱️ <b>Duration:</b> {duration_str} | 📦 <b>Size:</b> {aud_size} MB\n\n"
                else:
                    msg += f"📦 <b>Size:</b> {aud_size} MB\n\n"

                if aud_dl:
                    msg += (
                        f"🎵 <b>Audio ({aud_fmt} - {aud_size} MB):</b>\n"
                        f"<a href=\"{aud_dl}\">👉 Click to Download {aud_fmt} Audio</a>\n\n"
                    )
                if srt_dl:
                    msg += f"📝 <b>Subtitles (.SRT):</b> <a href=\"{srt_dl}\">Download SRT</a>\n"
                if lrc_dl:
                    msg += f"🎤 <b>Synced Lyrics (.LRC):</b> <a href=\"{lrc_dl}\">Download LRC</a>\n"
                if sub_dl:
                    msg += f"📄 <b>Subtitles JSON:</b> <a href=\"{sub_dl}\">Download JSON ({sub_size} MB)</a>\n"
                if cov_dl:
                    msg += f"🎨 <b>Cover Art (.JPG):</b> <a href=\"{cov_dl}\">Download Cover ({cov_size} MB)</a>\n"
                if tg_ts_block:
                    msg += f"\n⏱️ <b>Chapter Timestamps:</b>\n<pre>{tg_ts_block}</pre>\n"

                if aud_dl:
                    msg += (
                        f"\n⚡ <b>Fast Multi-Thread Download (aria2c):</b>\n"
                        f"<code>aria2c -s 16 -x 16 -o \"{aud_name}\" \"{aud_dl}\"</code>\n"
                    )
                msg += (
                    f"\n🌐 <b>Web Player &amp; Streaming Portal:</b>\n"
                    f"https://huggingface.co/spaces/ausable14/novels-stream"
                )
                send_telegram_message(msg)
                notify_hf_complete(
                    series_title=series_title,
                    chapter_range=chapter_range,
                    aud_dl=aud_dl if not zip_rec else "",
                    vid_dl=aud_dl if zip_rec else "",
                    aud_hf=aud_hf,
                    aud_size=aud_size,
                    vid_size=aud_size if zip_rec else 0,
                    cov_dl=cov_dl,
                    cov_size=cov_size,
                    srt_dl=srt_dl,
                    lrc_dl=lrc_dl,
                    sub_dl=sub_dl,
                    sub_size=sub_size,
                )

                # Also deliver audio directly to Telegram chat if <= 50MB (or Pyrogram configured)
                if audio_path and os.path.exists(audio_path):
                    send_telegram_file(
                        audio_path,
                        caption=f"🎧 <b>{title}</b> ({duration_str})",
                        thumb_path=cover_path,
                    )
                return True
            except Exception as e:
                print(f"[!] Hugging Face upload error: {e}. Falling back to Telegram...", flush=True)

        # Fallback to Telegram if HF_TOKEN missing or upload failed
        delivered = send_audio_bundle(
            audio_path=audio_path,
            cover_path=cover_path,
            subtitles_path=subtitles_path,
            srt_path=srt_path,
            lrc_path=lrc_path,
            timeline_path=timeline_path,
            caption=f"📖 <b>{title}</b>\n🎯 <b>Chapters:</b> {chapter_range}",
            title=title,
            series_title=series_title,
            chapter_range=chapter_range,
            try_hf_fallback=False,
        )
        return delivered

    if upload_target in ("telegram", "tg"):
        print(f"\n[i] Dispatching audio bundle to Telegram...", flush=True)
        caption = f"📖 <b>{title}</b>\n\n🎯 <b>Chapters:</b> {chapter_range}\n🏷️ <b>Series:</b> {series_title}"
        if tg_ts_block:
            caption += f"\n\n⏱️ <b>Chapter Timestamps:</b>\n<pre>{tg_ts_block}</pre>"
        delivered = send_audio_bundle(
            audio_path=audio_path,
            cover_path=cover_path,
            subtitles_path=subtitles_path,
            srt_path=srt_path,
            lrc_path=lrc_path,
            timeline_path=timeline_path,
            caption=caption,
            title=title,
            series_title=series_title,
            chapter_range=chapter_range,
            try_hf_fallback=True,
        )
        if delivered:
            notify_telegram_complete(series_title=series_title, chapter_range=chapter_range)
        return delivered

    print(f"\n[i] Target is '{upload_target}': saving complete audio bundle in ./output/...", flush=True)
    notify_patreon_ready(
        novel_title=series_title,
        chapter_range=chapter_range,
        filepath=audio_path,
        cover_path=cover_path,
        audio_path=audio_path,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
    )
    return True


def _find_existing_chapter_audio(ch_num: int):
    """Finds an already synthesized non-compilation chapter audio file."""
    for f in sorted(os.listdir("."), key=os.path.getmtime, reverse=True):
        if f.endswith((".opus", ".mp3", ".wav", ".m4a")) and "Chapters " not in f:
            if f"Chapter {ch_num}" in f or f"Episode {ch_num}" in f or f"_{ch_num}" in f:
                if os.path.exists(f) and os.path.getsize(f) > 1024 and (get_audio_duration(f) or 0) > 3.0:
                    return f
    return None


def _synthesize_chapter(input_file: str, threads: int, speed: float, target_format: str, extra_flags: list = None):
    """Runs audiobook_generator.py on a single chapter file and returns output audio path."""
    existing_audios = set(f for f in os.listdir(".") if f.endswith((".opus", ".mp3", ".wav", ".m4a")))
    cmd = [
        sys.executable,
        "-u",
        "audiobook_generator.py",
        "-i",
        input_file,
        "-t",
        str(threads),
        "-s",
        str(speed),
        "-f",
        target_format,
    ]
    if extra_flags:
        cmd.extend(extra_flags)

    ret = run_command_live(cmd)
    if ret != 0:
        return None

    current_audios = [f for f in os.listdir(".") if f.endswith((".opus", ".mp3", ".wav", ".m4a"))]
    new_audios = [f for f in current_audios if f not in existing_audios]
    if new_audios:
        return new_audios[0]

    ch_num, _ = extract_chapter_info_from_filename(input_file)
    for f in sorted(current_audios, key=os.path.getmtime, reverse=True):
        if f"Chapter {ch_num}" in f or f"Episode {ch_num}" in f or f"_{ch_num}" in f:
            return f
    return sorted(current_audios, key=os.path.getmtime, reverse=True)[0] if current_audios else None


def _move_to_completed(chapter_files: list):
    """Moves processed chapter files to ./chapters/completed/ if applicable."""
    for c_file in chapter_files:
        try:
            parent_dir = os.path.dirname(os.path.abspath(c_file))
            if os.path.basename(parent_dir) == "completed":
                continue
            completed_dir = os.path.join(parent_dir, "completed")
            os.makedirs(completed_dir, exist_ok=True)
            dest = os.path.join(completed_dir, os.path.basename(c_file))
            shutil.move(c_file, dest)
            print(f"[i] Moved completed chapter archive to: {dest}", flush=True)
        except Exception as e:
            print(f"[!] Warning moving {c_file}: {e}", flush=True)


def process_single_chapter(
    input_file: str,
    threads: int,
    speed: float,
    upload_target: str = "hf",
    runner_id: int = 1,
    batch_label: str = "",
    force_tts: bool = False,
    package_zip: bool = False,
    gen_flags: list = None,
) -> bool:
    """Synthesizes, masters, tags, and uploads a single chapter audio bundle."""
    upload_target = (upload_target or "hf").lower().strip()
    config = load_config()
    target_format = config.get("format", "opus").lower().strip()
    ch_num, ch_title = extract_chapter_info_from_filename(input_file)
    series_title = extract_series_title_from_chapters([input_file])

    print(f"\n============================================================", flush=True)
    print(f"🎧 PROCESSING SINGLE CHAPTER AUDIO: {os.path.basename(input_file)} -> {upload_target.upper()}", flush=True)
    print(f"============================================================", flush=True)

    notify_job_start(series_title, f"Chapter {ch_num}", runner_id=runner_id, batch_label=batch_label)

    audio_path = None if force_tts else _find_existing_chapter_audio(ch_num)
    if audio_path:
        print(f"[✓] Reusing existing chapter audio: {audio_path}", flush=True)
    else:
        audio_path = _synthesize_chapter(input_file, threads, speed, target_format, extra_flags=gen_flags)
        if not audio_path:
            print(f"[✗] Audiobook synthesis failed for {input_file}", flush=True)
            return False

    base = os.path.splitext(audio_path)[0]
    cover_path = f"{base}_cover.jpg" if os.path.exists(f"{base}_cover.jpg") else None
    if not cover_path:
        cover_path = os.path.abspath(f"{base}_cover.jpg")
        generate_cover_image(
            series_title=series_title,
            chapter_title=ch_title,
            chapter_number=str(ch_num or 1),
            author="Author",
            output_jpg_path=cover_path,
            cache_dir=".",
            input_dir="novel",
        )

    subtitles_path = f"{base}_subtitles.json" if os.path.exists(f"{base}_subtitles.json") else None
    dur = get_audio_duration(audio_path) or 0.0
    timeline_path = os.path.abspath(f"{base}_timeline.json")
    clean_t = re.sub(r"^(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+", "", ch_title, flags=re.I).strip()
    chapters_timeline = [{
        "number": ch_num,
        "title": clean_t or ch_title,
        "display_name": f"Chapter {ch_num}: {clean_t}" if clean_t else f"Chapter {ch_num}",
        "start": 0.0,
        "end": dur,
    }]
    with open(timeline_path, "w", encoding="utf-8") as tf:
        json.dump(chapters_timeline, tf, indent=2, ensure_ascii=False)

    notify_progress(2, "Embedding Chapters & Subtitles", 65, f"Chapter {ch_num} ({format_timestamp(dur)})", force=True)
    prep = prepare_audio_metadata_and_companions(
        audio_path=os.path.abspath(audio_path),
        cover_path=os.path.abspath(cover_path) if cover_path else None,
        subtitles_path=os.path.abspath(subtitles_path) if subtitles_path else None,
        chapters_timeline=chapters_timeline,
        series_title=series_title,
        chapter_range=str(ch_num),
    )

    notify_progress(3, f"Uploading to {upload_target.upper()}", 85, f"Dispatching {os.path.basename(audio_path)}", force=True)
    ok = dispatch_upload(
        audio_path=os.path.abspath(audio_path),
        title=f"{series_title} - {ch_title} | Audiobook",
        cover_path=os.path.abspath(cover_path) if cover_path else None,
        subtitles_path=os.path.abspath(subtitles_path) if subtitles_path else None,
        srt_path=prep.get("srt"),
        lrc_path=prep.get("lrc"),
        timeline_path=timeline_path,
        timestamps_block=f"00:00 {chapters_timeline[0]['display_name']}",
        duration_str=format_timestamp(dur),
        upload_target=upload_target,
        series_title=series_title,
        chapter_range=str(ch_num),
        package_zip=package_zip,
        runner_id=runner_id,
        batch_label=batch_label,
    )

    if ok and os.path.dirname(os.path.abspath(input_file)).endswith("chapters"):
        _move_to_completed([input_file])
    return ok


def process_multi_chapter_compilation(
    chapter_files: list,
    threads: int,
    speed: float,
    upload_target: str = "hf",
    runner_id: int = None,
    batch_label: str = None,
    part_num: int = None,
    total_parts: int = None,
    force_tts: bool = False,
    package_zip: bool = False,
    gen_flags: list = None,
) -> bool:
    """Synthesizes multiple chapters, stitches audio cleanly, embeds chapter markers & synced LRC, and uploads."""
    upload_target = (upload_target or "hf").lower().strip()
    eff_runner_id = runner_id if runner_id is not None else int(os.environ.get("RUNNER_ID", "1"))
    eff_batch_label = batch_label if batch_label is not None else os.environ.get("BATCH_LABEL", "")
    os.environ["RUNNER_ID"] = str(eff_runner_id)
    os.environ["BATCH_LABEL"] = str(eff_batch_label)

    config = load_config()
    target_format = config.get("format", "opus").lower().strip()
    bitrate = int(config.get("bitrate", 64 if target_format == "opus" else 192))
    opus_app = config.get("opus_application", "audio")

    series_title = extract_series_title_from_chapters(chapter_files)
    ch_nums = [extract_chapter_info_from_filename(c)[0] for c in chapter_files]
    range_prev = f"{min(ch_nums)}-{max(ch_nums)}" if ch_nums else f"{len(chapter_files)} chapters"

    part_str = f" [Part {part_num}/{total_parts}]" if part_num else ""
    print(f"\n============================================================", flush=True)
    print(f"🎧 COMPILATION AUDIO BATCH{part_str} [Runner #{eff_runner_id}]: {len(chapter_files)} Chapters -> {upload_target.upper()}", flush=True)
    print(f"============================================================", flush=True)

    notify_job_start(series_title, range_prev, runner_id=eff_runner_id, batch_label=eff_batch_label)

    chapter_metadata = []
    for idx, chapter_file in enumerate(chapter_files, start=1):
        ch_num, ch_title = extract_chapter_info_from_filename(chapter_file)
        print(f"\n[Chapter {idx}/{len(chapter_files)}] Preparing audio: {os.path.basename(chapter_file)}", flush=True)
        pct = int(((idx - 1) / len(chapter_files)) * 55)
        notify_progress(1, "TTS Synthesis & Mastering", pct, f"Chapter {ch_num} ({idx}/{len(chapter_files)})")

        audio_path = None if force_tts else _find_existing_chapter_audio(ch_num)
        if audio_path:
            print(f"[✓] Reusing existing audio for Chapter {ch_num}: {audio_path}", flush=True)
        else:
            audio_path = _synthesize_chapter(chapter_file, threads, speed, target_format, extra_flags=gen_flags)
            if not audio_path:
                print(f"[✗] Failed generating chapter audio for {chapter_file}", flush=True)
                return False

        if target_format == "opus" and not audio_path.endswith(".opus"):
            audio_path = ensure_opus_audio(audio_path, bitrate=bitrate, application=opus_app)

        dur = get_audio_duration(audio_path) or 0.0
        chapter_metadata.append({
            "file": chapter_file,
            "audio_file": audio_path,
            "number": ch_num,
            "title": ch_title,
            "duration": dur,
        })
        print(f"[✓] Chapter {ch_num} Audio: {audio_path} ({format_timestamp(dur)})", flush=True)
        gc.collect()

    # Optional duration split ONLY if explicitly configured in config.json (default 0 = disabled for audio-only)
    max_hours = float(config.get("max_compilation_hours", 0) or 0)
    total_dur = sum(c.get("duration", 0.0) for c in chapter_metadata)
    if part_num is not None:
        sub_batches = [(chapter_metadata, part_num, total_parts)]
    elif max_hours > 0 and total_dur > max_hours * 3600 and len(chapter_metadata) > 1:
        num_parts = math.ceil(total_dur / (max_hours * 3600))
        target_dur = total_dur / num_parts
        sub_batches, cur_sub, cur_dur = [], [], 0.0
        for meta in chapter_metadata:
            cur_sub.append(meta)
            cur_dur += meta.get("duration", 0.0)
            if cur_dur >= target_dur and len(sub_batches) < num_parts - 1:
                sub_batches.append((cur_sub, len(sub_batches) + 1, num_parts))
                cur_sub, cur_dur = [], 0.0
        if cur_sub:
            sub_batches.append((cur_sub, len(sub_batches) + 1, num_parts))
    else:
        sub_batches = [(chapter_metadata, None, None)]

    for sub_meta, p_num, tot_parts in sub_batches:
        sub_nums = [c["number"] for c in sub_meta]
        min_ch, max_ch = min(sub_nums), max(sub_nums)
        range_str = f"{min_ch}-{max_ch}" if min_ch != max_ch else f"{min_ch}"
        range_display = f"{min_ch} - {max_ch}" if min_ch != max_ch else f"{min_ch}"

        is_tensura = bool(series_title and ("tensura" in series_title.lower() or "slime" in series_title.lower()))
        novel_state_cfg = {}
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE, "r", encoding="utf-8") as sf:
                    s_data = json.load(sf)
                    for n_k, n_v in s_data.get("novels", {}).items():
                        if n_k.lower() in series_title.lower() or series_title.lower() in n_k.lower():
                            novel_state_cfg = n_v
                            break
            except Exception:
                pass

        show_part_label = novel_state_cfg.get("include_part_label", is_tensura) or (p_num is not None)
        part_tag_filename = f"_Part{p_num}" if p_num else ""
        part_tag_title = f" (Part {p_num})" if (p_num and show_part_label) else ""

        compilation_base = f"{series_title} - Chapters {min_ch:02d}-{max_ch:02d}{part_tag_filename}"
        merged_ext = ".opus" if target_format == "opus" else (".mp3" if target_format == "mp3" else ".wav")
        merged_audio_path = os.path.abspath(f"{compilation_base}{merged_ext}")
        merged_cover_path = os.path.abspath(f"{compilation_base}_cover.jpg")
        timeline_json_path = os.path.abspath(f"{compilation_base}_timeline.json")
        merged_subtitles_path = os.path.abspath(f"{compilation_base}_subtitles.json")

        sub_audios = [c["audio_file"] for c in sub_meta if c.get("audio_file")]
        if os.path.exists(merged_audio_path) and os.path.getsize(merged_audio_path) > 1024 and not force_tts:
            print(f"[✓] Reusing existing merged audio: {os.path.basename(merged_audio_path)}", flush=True)
        else:
            if target_format == "opus":
                sub_audios = [ensure_opus_audio(m, bitrate=bitrate, application=opus_app) for m in sub_audios]
            ok_stitch = stitch_audio(sub_audios, merged_audio_path, bitrate=bitrate, opus_application=opus_app)
            if not ok_stitch:
                print(f"[✗] Failed merging audio tracks into {merged_audio_path}", flush=True)
                return False

        part_duration = get_audio_duration(merged_audio_path) or 0.0
        print(f"[✓] Merged compilation audio ready: {format_timestamp(part_duration)}", flush=True)

        # Build aligned chapter timeline & sentence-level subtitles
        timestamps_text = []
        chapters_timeline = []
        merged_subs = []
        current_offset = 0.0

        for meta, aud_p in zip(sub_meta, sub_audios):
            track_dur = get_audio_duration(aud_p) or meta.get("duration", 0.0)
            ch_num = meta.get("number", 0)
            raw_t = meta.get("title", "")
            clean_t = re.sub(r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+", "", raw_t, flags=re.I).strip()
            if clean_t.lower() == raw_t.lower() and re.match(r"^(?:Chapter|Episode|Ch|Ep)\s*\d+$", raw_t, re.I):
                clean_t = ""

            display_name = f"Chapter {ch_num}: {clean_t}" if clean_t else f"Chapter {ch_num}"
            timestamps_text.append(f"{format_timestamp(current_offset)} {display_name}")
            chapters_timeline.append({
                "number": ch_num,
                "title": clean_t or raw_t,
                "display_name": display_name,
                "start": round(current_offset, 3),
                "end": round(current_offset + track_dur, 3),
            })

            ch_base = os.path.splitext(aud_p)[0]
            ch_sub_file = f"{ch_base}_subtitles.json"
            if os.path.exists(ch_sub_file):
                try:
                    with open(ch_sub_file, "r", encoding="utf-8") as sf:
                        for item in json.load(sf):
                            merged_subs.append({
                                "text": item["text"],
                                "start": round(item["start"] + current_offset, 3),
                                "end": round(item["end"] + current_offset, 3),
                                "chapter": ch_num,
                                "chapter_title": clean_t or raw_t,
                            })
                except Exception as e:
                    print(f"[!] Warning reading chapter subtitles: {e}", flush=True)

            current_offset += track_dur

        timestamps_block = "\n".join(timestamps_text)
        with open(timeline_json_path, "w", encoding="utf-8") as tj:
            json.dump(chapters_timeline, tj, indent=2, ensure_ascii=False)

        if merged_subs:
            with open(merged_subtitles_path, "w", encoding="utf-8") as msf:
                json.dump(merged_subs, msf, indent=2, ensure_ascii=False)

        generate_cover_image(
            series_title=series_title,
            chapter_title=f"Chapters {range_display}",
            chapter_number=range_display,
            author="Author",
            output_jpg_path=merged_cover_path,
            cache_dir=".",
            input_dir="novel",
            part_num=p_num if show_part_label else None,
            total_parts=tot_parts if show_part_label else None,
        )

        notify_progress(2, "Embedding Chapters & Subtitles", 70, f"{len(chapters_timeline)} chapters | {len(merged_subs)} lines", force=True)
        prep = prepare_audio_metadata_and_companions(
            audio_path=merged_audio_path,
            cover_path=merged_cover_path,
            subtitles_path=merged_subtitles_path if os.path.exists(merged_subtitles_path) else None,
            chapters_timeline=chapters_timeline,
            series_title=series_title,
            chapter_range=f"{range_display}{part_tag_title}",
        )

        release_title = f"{series_title} - Chapters {range_str}{part_tag_title} | Audiobook"
        notify_progress(3, f"Uploading to {upload_target.upper()}", 85, f"Transferring {os.path.basename(merged_audio_path)}...", force=True)

        dispatch_upload(
            audio_path=merged_audio_path,
            title=release_title,
            cover_path=merged_cover_path,
            subtitles_path=merged_subtitles_path if os.path.exists(merged_subtitles_path) else None,
            srt_path=prep.get("srt"),
            lrc_path=prep.get("lrc"),
            timeline_path=timeline_json_path,
            timestamps_block=timestamps_block,
            duration_str=format_timestamp(part_duration),
            upload_target=upload_target,
            series_title=series_title,
            chapter_range=range_str,
            package_zip=package_zip,
            runner_id=eff_runner_id,
            batch_label=eff_batch_label,
        )

    _move_to_completed(chapter_files)
    print(f"\n✨ AUDIO COMPILATION BATCH COMPLETE! ✨\n", flush=True)
    return True


def group_chapters_smartly(files: list, base_size: int = 10, exact: bool = False) -> list:
    """Groups chapters into contiguous chapter sequences of target batch size."""
    sorted_files = sorted(files, key=lambda x: extract_chapter_info_from_filename(x)[0])
    if not sorted_files:
        return []
    if base_size <= 1:
        return [[f] for f in sorted_files]

    sequences = []
    curr_seq = [sorted_files[0]]
    for f in sorted_files[1:]:
        prev_num = extract_chapter_info_from_filename(curr_seq[-1])[0]
        curr_num = extract_chapter_info_from_filename(f)[0]
        if curr_num == prev_num + 1:
            curr_seq.append(f)
        else:
            sequences.append(curr_seq)
            curr_seq = [f]
    sequences.append(curr_seq)

    all_batches = []
    for seq in sequences:
        n = len(seq)
        if exact:
            for j in range(0, n, base_size):
                all_batches.append(seq[j : j + base_size])
        elif n <= base_size:
            all_batches.append(seq)
        else:
            i = 0
            while i < n:
                if (n - i) <= int(base_size * 1.5):
                    all_batches.append(seq[i:n])
                    break
                all_batches.append(seq[i : i + base_size])
                i += base_size
    return all_batches


def main():
    config = load_config()

    parser = argparse.ArgumentParser(description="Automated Audio-Only Novel Audiobook Pipeline.")
    parser.add_argument("-i", "--input", help="Path to a chapter ZIP/HTML/TXT file OR directory.")
    parser.add_argument("-s", "--speed", type=float, help="Speech speed multiplier.")
    parser.add_argument("-t", "--threads", type=int, help="Parallel TTS worker threads.")
    parser.add_argument("--chapters-per-video", "--chapters-per-batch", dest="chapters_per_batch", type=int, default=None, help="Chapters to combine per audio compilation.")
    parser.add_argument("--chapters-per-zip", type=int, default=10, help="Default batch size when packaging for HF.")
    parser.add_argument("--upload-target", "--target", "--dest", default=os.getenv("UPLOAD_TARGET") or config.get("upload_target", "hf"), choices=["hf", "huggingface", "telegram", "tg", "none", "patreon", "local"], help="Upload destination target.")
    parser.add_argument("--runner-id", type=int, default=int(os.environ.get("RUNNER_ID", "1")), help="Runner ID for parallel execution.")
    parser.add_argument("--batch-label", default=os.environ.get("BATCH_LABEL", ""), help="Batch label (e.g. 1/2).")
    parser.add_argument("--part", "--part-num", type=int, default=int(os.environ.get("RUNNER_PART") or os.environ.get("PART_NUM") or 0) or None, help="1-based part number for parallel runner slicing.")
    parser.add_argument("--total-parts", type=int, default=int(os.environ.get("TOTAL_PARTS", 0)) or None, help="Total parallel parts.")
    parser.add_argument("--force-tts", action="store_true", help="Force TTS synthesis even if matching audio exists.")
    parser.add_argument("--package-zip", action="store_true", default=False, help="Also package HF bundle into a single ZIP archive instead of individual playable files.")
    parser.add_argument("--align", choices=["cadence", "whisper"], default=None, help="Subtitle alignment mode.")
    parser.add_argument("--expressions", action="store_true", dest="expressions", default=None, help="Enable S2.1 expression tags.")
    parser.add_argument("--no-expressions", action="store_false", dest="expressions", help="Disable S2.1 expression tags.")
    parser.add_argument("--master", action="store_true", dest="master_audio", default=None, help="Enable audio mastering.")
    parser.add_argument("--no-master", action="store_false", dest="master_audio", help="Disable audio mastering.")
    # Backward-compatible no-op flags
    parser.add_argument("--audio-only", "--skip-video", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-p", "--privacy", default="private", help=argparse.SUPPRESS)

    args = parser.parse_args()

    runner_id = args.runner_id
    batch_label = args.batch_label or ""
    os.environ["RUNNER_ID"] = str(runner_id)
    os.environ["BATCH_LABEL"] = str(batch_label)

    speed = args.speed or config.get("speed", 1.0)
    threads = args.threads or config.get("threads", 16)
    upload_target = (args.upload_target or "hf").lower().strip()

    gen_flags = []
    if args.align:
        gen_flags.extend(["--align", args.align])
    if args.expressions is True:
        gen_flags.append("--expressions")
    elif args.expressions is False:
        gen_flags.append("--no-expressions")
    if args.master_audio is True:
        gen_flags.append("--master")
    elif args.master_audio is False:
        gen_flags.append("--no-master")

    novel_cpv = None
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as sf:
                s_data = json.load(sf)
                active = s_data.get("active_novel")
                if active and active in s_data.get("novels", {}):
                    n_cfg = s_data["novels"][active]
                    novel_cpv = n_cfg.get("chapters_per_video") or n_cfg.get("daily_count")
        except Exception:
            pass

    chapters_per_batch = (
        args.chapters_per_batch
        if args.chapters_per_batch is not None
        else (novel_cpv or config.get("chapters_per_batch") or config.get("chapters_per_video") or 10)
    )

    input_path = args.input or "./chapters"
    if os.path.isdir(input_path):
        files_to_process = []
        for root, _, files in os.walk(input_path):
            if "completed" in root:
                continue
            for file in sorted(files):
                full_path = os.path.join(root, file)
                if is_valid_chapter_file(full_path):
                    files_to_process.append(full_path)

        files_to_process.sort(key=lambda x: extract_chapter_info_from_filename(x)[0])
        print(f"[i] Found {len(files_to_process)} chapter file(s) in: {input_path}", flush=True)
        if not files_to_process:
            print("[!] No pending chapter files found to process.")
            return

        part_num, total_parts = args.part, args.total_parts
        cpv = args.chapters_per_batch or 0
        if total_parts and total_parts > 1:
            total_files = len(files_to_process)
            part_idx = max(1, part_num or 1)
            if cpv > 0 and total_files <= cpv:
                print(f"[🧩 PART SLICER] Runner Part {part_idx}/{total_parts}: exact batch ({total_files} chapters).")
            elif total_files >= total_parts:
                chunk_size = math.ceil(total_files / total_parts)
                start_idx = (part_idx - 1) * chunk_size
                end_idx = min(start_idx + chunk_size, total_files)
                files_to_process = files_to_process[start_idx:end_idx]

        if part_num is not None and args.chapters_per_batch is None:
            chapters_per_batch = len(files_to_process)

        batches = group_chapters_smartly(files_to_process, base_size=chapters_per_batch, exact=False)
        print(f"[i] Formed {len(batches)} audio batch(es): {[len(b) for b in batches]} chapters per batch -> {upload_target.upper()}", flush=True)

        for b_idx, batch in enumerate(batches, start=1):
            print(f"\n▶ Starting Audio Batch {b_idx}/{len(batches)} ({len(batch)} chapters)...", flush=True)
            if len(batch) > 1:
                process_multi_chapter_compilation(
                    batch,
                    threads=threads,
                    speed=speed,
                    upload_target=upload_target,
                    runner_id=runner_id,
                    batch_label=batch_label,
                    part_num=part_num,
                    total_parts=total_parts,
                    force_tts=args.force_tts,
                    package_zip=args.package_zip,
                    gen_flags=gen_flags,
                )
            else:
                process_single_chapter(
                    batch[0],
                    threads=threads,
                    speed=speed,
                    upload_target=upload_target,
                    runner_id=runner_id,
                    batch_label=batch_label,
                    force_tts=args.force_tts,
                    package_zip=args.package_zip,
                    gen_flags=gen_flags,
                )
    else:
        process_single_chapter(
            input_path,
            threads=threads,
            speed=speed,
            upload_target=upload_target,
            runner_id=runner_id,
            batch_label=batch_label,
            force_tts=args.force_tts,
            package_zip=args.package_zip,
            gen_flags=gen_flags,
        )


if __name__ == "__main__":
    main()
