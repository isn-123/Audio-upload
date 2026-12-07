#!/usr/bin/env python3
"""
Audio-Only Automated Pipeline:
Generate Mastered Audiobook -> Tag Chapters/Cover/Subtitles -> Upload to HF / Telegram / Local Output.
Supports single-chapter and multi-chapter compilations with parallel runner slicing.
"""

import argparse
import concurrent.futures
import gc
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import zipfile

_UPLOAD_LOCK = threading.Lock()

from bs4 import BeautifulSoup

from audio_utils import (
    ensure_opus_audio,
    format_timestamp,
    get_audio_duration,
    load_config,
    stitch_audio,
)
from audiobook_generator import generate_cover_image
from cover_generator import extract_episode_subtitle
from hf_uploader import package_chapters_bundle_into_zip, upload_zip_bundles_to_hf
from telegram_tracker import notify_hf_complete, notify_job_start, notify_progress, notify_telegram_complete
from telegram_uploader import (
    bundle_to_output,
    notify_patreon_ready,
    prepare_audio_metadata_and_companions,
    send_audio_bundle,
    send_telegram_file,
    send_telegram_message,
    send_telegram_photo,
    send_zip_bundle_to_telegram,
)
from trigger_novels_stream_sync import run_post_upload_sync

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
    """Detects series title from explicit override, ComicInfo.xml, state.json, or novel directory."""
    env_override = (os.environ.get("SERIES_TITLE") or "").strip()
    if env_override:
        return env_override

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
        first_base = os.path.splitext(os.path.basename(first_file))[0]
        m_prefix = re.match(
            r"^(.+?)\s+-\s+(?:Chapter|Episode|Ch\.?|Ep\.?)\s*\d+\b",
            first_base,
            re.IGNORECASE,
        )
        if m_prefix:
            cand = m_prefix.group(1).strip()
            if cand and not re.match(r"^(?:Chapter|Episode|Ch\.?|Ep\.?)\b", cand, re.IGNORECASE):
                return cand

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


_THREAD_SERIES_CONTEXT = threading.local()


def _build_chapter_audio_output_path(input_file: str, series_title: str = "", target_format: str = "opus"):
    """Computes a deterministic, chapter-specific output audio filename for `-o` isolation."""
    if not input_file:
        return None
    ext = (target_format or "opus").lstrip(".").lower() or "opus"
    xml_meta = {}
    file_title = ""
    low = input_file.lower()
    if low.endswith(".zip") and os.path.exists(input_file):
        try:
            import xml.etree.ElementTree as ET
            import zipfile

            with zipfile.ZipFile(input_file, "r") as zf:
                for member in zf.namelist():
                    if os.path.basename(member).lower() == "comicinfo.xml":
                        root = ET.fromstring(zf.read(member))
                        for child in root:
                            tag = child.tag.split("}")[-1].lower()
                            if tag in ("title", "series", "writer", "number"):
                                xml_meta[tag] = child.text
                        break
        except Exception:
            pass
    elif low.endswith((".html", ".htm", ".xhtml")) and os.path.exists(input_file):
        try:
            with open(input_file, "r", encoding="utf-8", errors="ignore") as f:
                raw_html = f.read(16384)
            m_t = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.IGNORECASE | re.DOTALL)
            if m_t:
                file_title = re.sub(r"\s+", " ", m_t.group(1)).strip()
        except Exception:
            pass

    eff_series = (series_title or getattr(_THREAD_SERIES_CONTEXT, "series_title", "") or "").strip()
    if eff_series in ("Novel Audiobook", "Audiobook"):
        eff_series = ""

    try:
        from audiobook_generator import resolve_chapter_metadata, sanitize_filename_component
        meta = resolve_chapter_metadata(
            xml_meta,
            file_title=file_title,
            input_path=input_file,
            series_env=eff_series,
        )
        clean_series = sanitize_filename_component(meta.get("series") or "")
        clean_title = sanitize_filename_component(meta.get("title") or "")
        ch_num_str = str(meta.get("number") or "").strip()
    except Exception:
        ch_num, ch_t = extract_chapter_info_from_filename(input_file)
        clean_series = re.sub(r'[\\/:*?"<>|]+', "-", eff_series).strip(" .")
        clean_title = re.sub(r'[\\/:*?"<>|]+', "-", ch_t or f"Chapter {ch_num or 1}").strip(" .")
        ch_num_str = str(ch_num or 1)

    if ch_num_str and ch_num_str != "0" and not re.search(rf"(?<!\d)0*{re.escape(ch_num_str)}(?!\d)", clean_title):
        if clean_title and clean_title.lower() not in ("unknown title", "chapter"):
            clean_title = f"Chapter {ch_num_str} - {clean_title}"
        else:
            clean_title = f"Chapter {ch_num_str}"

    if clean_series and clean_series.lower() not in ("audiobook", "novel audiobook"):
        return f"{clean_series} - {clean_title}.{ext}"
    return f"{clean_title}.{ext}"


def _ensure_series_assets_uploaded_on_hf(series_titles: list, upload_target: str = "hf") -> None:
    """Ensures 2:3 series_cover and 16:9 series_poster exist on HF for uploaded series."""
    if str(upload_target or "").strip().lower() != "hf":
        return

    seen = set()
    unique_titles = []
    for st in series_titles or []:
        clean = str(st or "").strip()
        if not clean or clean in ("Novel Audiobook", "Audiobook"):
            continue
        key = clean.lower()
        if key not in seen:
            seen.add(key)
            unique_titles.append(clean)
    if not unique_titles:
        return

    try:
        import tempfile
        import cover_generator as cg
        import hf_uploader
        import novel_info_manager as nim
    except Exception as e:
        print(f"[!] Warning: Series cover/poster helper unavailable: {e}", flush=True)
        return

    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    if not hf_token:
        return
    for series_title in unique_titles:
        try:
            existing = hf_uploader.fetch_hf_db_records(series_title, token=hf_token) or []
            roles = {str(r.get("role") or "").strip().lower() for r in existing if isinstance(r, dict)}
            need_cover = "series_cover" not in roles
            need_poster = "series_poster" not in roles
            if not need_cover and not need_poster:
                continue

            print(
                f"\n🎨 Ensuring series artwork on Hugging Face for '{series_title}' "
                f"(missing: {', '.join([x for x, m in [('series_cover', need_cover), ('series_poster', need_poster)] if m])})...",
                flush=True,
            )
            has_local_cover = any(os.path.exists(os.path.join("./novel", f"{series_title}_cover.{ext}")) for ext in ("jpg", "jpeg", "png", "webp"))
            has_local_bg = any(os.path.exists(os.path.join("./novel", f"{series_title}_thumb_bg.{ext}")) for ext in ("png", "jpg", "jpeg", "webp"))
            if not has_local_cover or not has_local_bg:
                try:
                    nim.ensure_novel_assets(series_title, target_dir="./novel")
                    nim.ensure_novel_font(series_title, target_dir="./fonts")
                except Exception as asset_err:
                    print(f"[!] Non-fatal GDrive series asset prefetch warning for '{series_title}': {asset_err}", flush=True)

            with tempfile.TemporaryDirectory(prefix="ns_series_assets_") as tmp_assets_dir:
                assets = cg.generate_series_assets_bundle(series_title, out_dir=tmp_assets_dir) or {}
                cov_path = assets.get("cover") if (need_cover and assets.get("cover") and os.path.exists(assets["cover"])) else None
                pos_path = assets.get("poster") if (need_poster and assets.get("poster") and os.path.exists(assets["poster"])) else None
                if cov_path or pos_path:
                    res = hf_uploader.upload_series_covers_to_hf(
                        series_title=series_title,
                        cover_path=cov_path,
                        poster_path=pos_path,
                        token=hf_token or None,
                    )
                    print(f"[✓] Uploaded series artwork to HF for '{series_title}': {list((res or {}).keys())}", flush=True)
                else:
                    print(f"[!] Warning: Could not generate series_cover/series_poster for '{series_title}'.", flush=True)
        except Exception as exc:
            print(f"[!] Non-fatal error syncing series cover/poster for '{series_title}': {exc}", flush=True)


def run_command_live(cmd: list, env: dict = None) -> int:
    """Executes subcommand and streams output line-by-line in real time."""
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
    for line in iter(process.stdout.readline, ""):
        print(line, end="", flush=True)
    process.stdout.close()
    return process.wait()


def _resolve_novel_author(series_title: str, default: str = "") -> str:
    """Resolves author from local metadata / GDrive registry when available."""
    if not series_title or series_title == "Audiobook":
        return default
    try:
        from novel_info_manager import get_novel_info
        info = get_novel_info(series_title)
        if info and info.get("author") and info["author"] != "Unknown Writer":
            return info["author"]
    except Exception:
        pass
    return default


def _extract_clean_track_title(full_title: str, series_title: str, chapter_range: str) -> str:
    """Returns a concise track title free of redundant series prefix or '| Audiobook' suffix."""
    t = re.sub(r"\s*\|\s*Audiobook\s*$", "", str(full_title or "").strip(), flags=re.I)
    if series_title:
        prefix = f"{series_title} - "
        if t.lower().startswith(prefix.lower()):
            t = t[len(prefix):].strip()
    return t or (f"Chapter {chapter_range}" if chapter_range else "Audiobook")


def _build_hf_release_markup(
    aud_dl: str = "",
    aud_size: float = 0,
    portal_url: str = "https://huggingface.co/spaces/ausable14/novels-stream",
    srt_dl: str = "",
    lrc_dl: str = "",
    sub_dl: str = "",
    cov_dl: str = "",
) -> dict:
    """Builds clean Telegram inline_keyboard rows for the HF release card."""
    rows = []
    primary = []
    if aud_dl:
        size_label = f" ({aud_size} MB)" if aud_size else ""
        primary.append({"text": f"🎧 Download Audio{size_label}", "url": aud_dl})
    if portal_url:
        primary.append({"text": "🌐 Web Player", "url": portal_url})
    if primary:
        rows.append(primary)

    companions = []
    if srt_dl:
        companions.append({"text": "📝 SRT", "url": srt_dl})
    if lrc_dl:
        companions.append({"text": "🎤 LRC", "url": lrc_dl})
    if sub_dl:
        companions.append({"text": "📄 JSON", "url": sub_dl})
    if cov_dl:
        companions.append({"text": "🎨 Cover", "url": cov_dl})
    if companions:
        rows.append(companions)
    return {"inline_keyboard": rows} if rows else {}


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
    author: str = "",
    extra_meta: dict = None,
    manage_tracker: bool = True,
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

    ts_lines = [ln.strip() for ln in (timestamps_block or "").splitlines() if ln.strip()]
    tg_ts_block = ""
    if len(ts_lines) > 1:
        if len(ts_lines) <= 15:
            tg_ts_block = "\n".join(ts_lines)
        else:
            tg_ts_block = "\n".join(ts_lines[:12]) + f"\n... and {len(ts_lines) - 12} more chapters"

    track_title = _extract_clean_track_title(title, series_title, chapter_range)
    resolved_author = author or _resolve_novel_author(series_title)
    track_performer = (
        f"{series_title} · {resolved_author}"
        if (series_title and resolved_author)
        else (series_title or "Audiobook")
    )
    clean_batch = str(batch_label or "").strip()
    batch_suffix = f" ({html.escape(clean_batch)})" if (clean_batch and clean_batch.lower() != "manual") else ""
    safe_series = html.escape(str(series_title or "Audiobook"))
    safe_track = html.escape(track_title)
    safe_ch = html.escape(str(chapter_range or ""))

    if upload_target in ("hf", "huggingface"):
        print(f"\n[i] Dispatching audio bundle upload to Hugging Face...", flush=True)
        from hf_uploader import upload_bundle_to_hf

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
                    extra_meta=extra_meta,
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
                cov_dl = cov_rec.get("download_url", "")
                cov_size = cov_rec.get("size_mb", 0)
                srt_dl = srt_rec.get("download_url", "")
                lrc_dl = lrc_rec.get("download_url", "")
                sub_dl = sub_rec.get("download_url", "")
                sub_size = sub_rec.get("size_mb", 0)
                portal_url = "https://huggingface.co/spaces/ausable14/novels-stream"

                aud_fmt = os.path.splitext(audio_path)[1].lstrip(".").upper() or "AUDIO"
                meta_parts = [f"🎯 <b>Ch:</b> {safe_ch}"]
                if duration_str:
                    meta_parts.append(f"⏱️ {html.escape(duration_str)}")
                meta_parts.append(f"📦 {aud_size} MB ({aud_fmt})")

                card_caption = (
                    f"🎧 <b>{safe_track}</b>\n"
                    f"📖 <i>{safe_series}</i>{batch_suffix}\n"
                    + ("  ·  ".join(meta_parts))
                )
                if tg_ts_block and len(card_caption) + len(tg_ts_block) + 48 <= 1000:
                    card_caption += f"\n\n<pre>{html.escape(tg_ts_block)}</pre>"

                markup = _build_hf_release_markup(
                    aud_dl=aud_dl,
                    aud_size=aud_size,
                    portal_url=portal_url,
                    srt_dl=srt_dl,
                    lrc_dl=lrc_dl,
                    sub_dl=sub_dl,
                    cov_dl=cov_dl,
                )

                if manage_tracker:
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

                if cover_path and os.path.exists(cover_path):
                    send_telegram_photo(cover_path, caption=card_caption, reply_markup=markup or None)
                else:
                    send_telegram_message(card_caption, reply_markup=markup or None, disable_web_page_preview=True)

                if audio_path and os.path.exists(audio_path):
                    track_cap = f"⏱️ {html.escape(duration_str)}  ·  📦 {aud_size} MB" if duration_str else f"📦 {aud_size} MB"
                    send_telegram_file(
                        audio_path,
                        caption=track_cap,
                        thumb_path=cover_path,
                        title=track_title,
                        performer=track_performer,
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
            title=track_title,
            series_title=series_title,
            chapter_range=chapter_range,
            try_hf_fallback=False,
            author=resolved_author,
            duration_str=duration_str,
        )
        if delivered and manage_tracker:
            notify_telegram_complete(
                series_title=series_title,
                chapter_range=chapter_range,
                details="Delivered to Telegram (HF Fallback)",
            )
        return delivered

    if upload_target in ("telegram", "tg"):
        print(f"\n[i] Dispatching audio bundle to Telegram...", flush=True)
        aud_mb = round(os.path.getsize(audio_path) / (1024 * 1024), 2) if os.path.exists(audio_path) else 0
        tg_cap = f"⏱️ {html.escape(duration_str)}  ·  📦 {aud_mb} MB" if duration_str else f"📦 {aud_mb} MB"
        if tg_ts_block and len(tg_cap) + len(tg_ts_block) + 20 <= 1000:
            tg_cap += f"\n\n<pre>{html.escape(tg_ts_block)}</pre>"
        delivered = send_audio_bundle(
            audio_path=audio_path,
            cover_path=cover_path,
            subtitles_path=subtitles_path,
            srt_path=srt_path,
            lrc_path=lrc_path,
            timeline_path=timeline_path,
            caption=tg_cap,
            title=track_title,
            series_title=series_title,
            chapter_range=chapter_range,
            try_hf_fallback=True,
            author=resolved_author,
            duration_str=duration_str,
        )
        if delivered and manage_tracker:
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


def _audio_filename_matches_chapter(fname: str, ch_num: int, series_title: str = "") -> bool:
    """Checks whether a single-chapter audio filename belongs to an exact chapter number (no prefix substring collisions)."""
    if ch_num is None or int(ch_num) <= 0:
        return False
    base_name = os.path.basename(fname)
    if "Chapters " in base_name:
        return False
    stem = os.path.splitext(base_name)[0]
    eff_series = (series_title or "").strip()
    if eff_series and eff_series not in ("Novel Audiobook", "Audiobook") and " - " in stem:
        prefix = stem.split(" - ", 1)[0].strip().lower()
        p_norm = re.sub(r"[^a-z0-9]+", "", prefix)
        s_norm = re.sub(r"[^a-z0-9]+", "", eff_series.lower())
        if p_norm and s_norm and p_norm != s_norm:
            return False
    num_pat = rf"0*{int(ch_num)}(?!\d)"
    return bool(
        re.search(rf"(?:^|[\s\-_:])(?:Chapter|Episode|Ch\.?|Ep\.?)\s*(?:[-–—:]\s*)?{num_pat}", stem, re.I)
        or re.search(rf"(?:^|_|\-){num_pat}$", stem)
    )


def _find_existing_chapter_audio(ch_num: int, series_title: str = ""):
    """Finds an already synthesized non-compilation chapter audio file."""
    for f in sorted(os.listdir("."), key=os.path.getmtime, reverse=True):
        if f.endswith((".opus", ".mp3", ".wav", ".m4a")) and _audio_filename_matches_chapter(f, ch_num, series_title=series_title):
            if os.path.exists(f) and os.path.getsize(f) > 1024 and (get_audio_duration(f) or 0) > 3.0:
                return f
    return None


def _synthesize_chapter(
    input_file: str,
    threads: int,
    speed: float,
    target_format: str,
    extra_flags: list = None,
    output_path: str = None,
    series_title: str = "",
    suppress_progress: bool = False,
):
    """Runs audiobook_generator.py on a single chapter file with isolated `-o` output and env."""
    eff_series = (series_title or getattr(_THREAD_SERIES_CONTEXT, "series_title", "") or "").strip()
    if eff_series in ("Novel Audiobook", "Audiobook"):
        eff_series = ""

    target_output = output_path or _build_chapter_audio_output_path(
        input_file,
        series_title=eff_series,
        target_format=target_format,
    )
    has_output_flag = bool(extra_flags and any(str(fl) in ("-o", "--output") for fl in extra_flags))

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
    if target_output and not has_output_flag:
        cmd.extend(["-o", target_output])
    if extra_flags:
        cmd.extend(extra_flags)

    supp_ctx = bool(suppress_progress or getattr(_THREAD_SERIES_CONTEXT, "suppress_progress", False))
    child_env = None
    if eff_series or supp_ctx:
        child_env = os.environ.copy()
        if eff_series:
            child_env["SERIES_TITLE"] = eff_series
        if supp_ctx:
            child_env["TG_SUPPRESS_PROGRESS"] = "1"

    ret = run_command_live(cmd, env=child_env)
    if ret != 0:
        return None

    if target_output and os.path.exists(target_output) and os.path.getsize(target_output) > 0:
        if os.path.dirname(os.path.abspath(target_output)) == os.path.abspath("."):
            return os.path.basename(target_output)
        return target_output

    current_audios = [f for f in os.listdir(".") if f.endswith((".opus", ".mp3", ".wav", ".m4a"))]
    ch_num, _ = extract_chapter_info_from_filename(input_file)
    for f in sorted(current_audios, key=os.path.getmtime, reverse=True):
        if _audio_filename_matches_chapter(f, ch_num, series_title=eff_series):
            return f
    return None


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
    defer_upload: bool = False,
    manage_tracker: bool = True,
):
    """Synthesizes, masters, tags, and uploads a single chapter audio bundle."""
    upload_target = (upload_target or "hf").lower().strip()
    config = load_config()
    target_format = config.get("format", "opus").lower().strip()
    ch_num, ch_title = extract_chapter_info_from_filename(input_file)
    series_title = extract_series_title_from_chapters([input_file])

    print(f"\n============================================================", flush=True)
    print(f"🎧 PROCESSING SINGLE CHAPTER AUDIO: {os.path.basename(input_file)} -> {upload_target.upper()}", flush=True)
    print(f"============================================================", flush=True)

    if manage_tracker:
        notify_job_start(series_title, f"Chapter {ch_num}", runner_id=runner_id, batch_label=batch_label, reuse_existing=True)

    audio_path = None if force_tts else _find_existing_chapter_audio(ch_num, series_title=series_title)
    reused_audio = bool(audio_path)
    if audio_path:
        print(f"[✓] Reusing existing chapter audio: {audio_path}", flush=True)
    else:
        prev_thread_series = getattr(_THREAD_SERIES_CONTEXT, "series_title", "")
        prev_thread_supp = getattr(_THREAD_SERIES_CONTEXT, "suppress_progress", False)
        _THREAD_SERIES_CONTEXT.series_title = series_title
        _THREAD_SERIES_CONTEXT.suppress_progress = not manage_tracker
        try:
            audio_path = _synthesize_chapter(
                input_file,
                threads,
                speed,
                target_format,
                extra_flags=gen_flags,
            )
        finally:
            _THREAD_SERIES_CONTEXT.series_title = prev_thread_series
            _THREAD_SERIES_CONTEXT.suppress_progress = prev_thread_supp
        if not audio_path:
            print(f"[✗] Audiobook synthesis failed for {input_file}", flush=True)
            return False

    with _UPLOAD_LOCK:
        resolved_author = _resolve_novel_author(series_title, default="Author")
        base = os.path.splitext(audio_path)[0]
        cov_ext = str(load_config().get("cover_format", "webp")).lower().lstrip(".") or "webp"
        existing_cover = next((p for p in [f"{base}_cover.{cov_ext}", f"{base}_cover.webp", f"{base}_cover.jpg"] if os.path.exists(p)), None)
        if not reused_audio or not existing_cover:
            cover_path = os.path.abspath(f"{base}_cover.{cov_ext}")
            generate_cover_image(
                series_title=series_title,
                chapter_title=ch_title,
                chapter_number=str(ch_num or 1),
                author=resolved_author,
                output_jpg_path=cover_path,
                cache_dir=".",
                input_dir="novel",
            )
        else:
            cover_path = existing_cover

        subtitles_path = f"{base}_subtitles.json" if os.path.exists(f"{base}_subtitles.json") else None
        dur = get_audio_duration(audio_path) or 0.0
        timeline_path = os.path.abspath(f"{base}_timeline.json")
        clean_t = extract_episode_subtitle(ch_title)
        chapters_timeline = [{
            "number": ch_num,
            "title": clean_t or ch_title,
            "display_name": f"Chapter {ch_num}: {clean_t}" if clean_t else f"Chapter {ch_num}",
            "start": 0.0,
            "end": dur,
        }]
        with open(timeline_path, "w", encoding="utf-8") as tf:
            json.dump(chapters_timeline, tf, indent=2, ensure_ascii=False)

        if manage_tracker:
            notify_progress(2, "Embedding Chapters & Subtitles", 65, f"Chapter {ch_num} ({format_timestamp(dur)})", force=True)
        prep = prepare_audio_metadata_and_companions(
            audio_path=os.path.abspath(audio_path),
            cover_path=os.path.abspath(cover_path) if cover_path else None,
            subtitles_path=os.path.abspath(subtitles_path) if subtitles_path else None,
            chapters_timeline=chapters_timeline,
            series_title=series_title,
            chapter_range=str(ch_num),
        )

        single_extra_meta = {
            "chapters": [ch_num],
            "chapter_number": ch_num,
            "title": chapters_timeline[0]["title"],
            "duration_sec": round(float(dur or 0.0), 3),
            "author": "" if resolved_author == "Author" else resolved_author,
        }

        if defer_upload:
            return {
                "audio_path": os.path.abspath(audio_path),
                "cover_path": os.path.abspath(cover_path) if cover_path else None,
                "subtitles_path": os.path.abspath(subtitles_path) if subtitles_path else None,
                "timeline_path": timeline_path,
                "srt_path": prep.get("srt"),
                "lrc_path": prep.get("lrc"),
                "chapter_range": str(ch_num),
                "series_title": series_title,
                "extra_meta": single_extra_meta,
                "_input_file": input_file,
            }

        if manage_tracker:
            notify_progress(3, f"Uploading to {upload_target.upper()}", 85, f"Chapter {ch_num} -> {upload_target.upper()}", force=True)
        dispatch_kwargs = dict(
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
            author="" if resolved_author == "Author" else resolved_author,
            extra_meta=single_extra_meta,
        )
        if not manage_tracker:
            dispatch_kwargs["manage_tracker"] = False
        ok = dispatch_upload(**dispatch_kwargs)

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
            prev_comp_supp = getattr(_THREAD_SERIES_CONTEXT, "suppress_progress", False)
            _THREAD_SERIES_CONTEXT.suppress_progress = True
            try:
                audio_path = _synthesize_chapter(chapter_file, threads, speed, target_format, extra_flags=gen_flags)
            finally:
                _THREAD_SERIES_CONTEXT.suppress_progress = prev_comp_supp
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

        cov_ext = str(load_config().get("cover_format", "webp")).lower().lstrip(".") or "webp"
        compilation_base = f"{series_title} - Chapters {min_ch:02d}-{max_ch:02d}{part_tag_filename}"
        merged_ext = ".opus" if target_format == "opus" else (".mp3" if target_format == "mp3" else ".wav")
        merged_audio_path = os.path.abspath(f"{compilation_base}{merged_ext}")
        merged_cover_path = os.path.abspath(f"{compilation_base}_cover.{cov_ext}")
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

        resolved_author = _resolve_novel_author(series_title, default="Author")
        generate_cover_image(
            series_title=series_title,
            chapter_title=f"Chapters {range_display}",
            chapter_number=range_display,
            author=resolved_author,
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
        notify_progress(3, f"Uploading to {upload_target.upper()}", 85, f"Chapters {range_str} -> {upload_target.upper()}", force=True)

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
            author="" if resolved_author == "Author" else resolved_author,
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


def _finalize_deferred_bundles(
    deferred_bundles: list[dict],
    chapters_per_zip: int,
    upload_target: str,
    upload_telegram: bool,
) -> bool:
    """Packages collected single-chapter bundles into uncompressed ZIP archives and uploads them."""
    if not deferred_bundles:
        return True

    deferred_bundles.sort(
        key=lambda b: (0, int(str(b.get("chapter_range", ""))))
        if str(b.get("chapter_range", "")).isdigit()
        else (1, str(b.get("chapter_range", "")))
    )
    series_title = deferred_bundles[0].get("series_title") or "Novel"
    clean_series = re.sub(r'[\\/:*?"<>|]+', "_", series_title).strip() or "Novel"

    if upload_target in ("hf", "huggingface"):
        recs = upload_zip_bundles_to_hf(
            bundles=deferred_bundles,
            chapters_per_zip=chapters_per_zip,
            path_in_repo=series_title,
            series_title=series_title,
            upload_telegram=upload_telegram,
        )
        ok = bool(recs)
        if ok:
            to_complete = [
                b["_input_file"]
                for b in deferred_bundles
                if b.get("_input_file") and os.path.dirname(os.path.abspath(b["_input_file"])).endswith("chapters")
            ]
            _move_to_completed(to_complete)
            all_nums = sorted({
                int(ch)
                for r in recs
                for ch in (r.get("chapters") or [])
                if ch is not None
            })
            rng_label = (
                f"{all_nums[0]}-{all_nums[-1]}"
                if len(all_nums) > 1
                else (str(all_nums[0]) if all_nums else f"{len(deferred_bundles)} chapters")
            )
            total_mb = round(sum(float(r.get("size_mb") or 0) for r in recs), 2)
            try:
                notify_hf_complete(series_title=series_title, chapter_range=rng_label, aud_size=total_mb)
            except Exception:
                pass
        return ok

    if upload_target in ("telegram", "tg"):
        all_ok = True
        eff_cpz = max(1, int(chapters_per_zip or len(deferred_bundles)))
        for idx in range(0, len(deferred_bundles), eff_cpz):
            chunk = deferred_bundles[idx : idx + eff_cpz]
            nums = [int(b["chapter_range"]) for b in chunk if str(b.get("chapter_range", "")).isdigit()]
            rng = f"{min(nums)}-{max(nums)}" if len(nums) > 1 else (str(nums[0]) if nums else str(idx + 1))
            zip_out = os.path.abspath(f"{clean_series} - Chapters {rng}.zip")
            _, entries = package_chapters_bundle_into_zip(
                zip_output_path=zip_out,
                bundles=chunk,
                series_title=series_title,
                chapter_range=rng,
            )
            thumb = next((b.get("cover_path") for b in chunk if b.get("cover_path") and os.path.exists(b["cover_path"])), None)
            try:
                ok = send_zip_bundle_to_telegram(
                    zip_path=zip_out,
                    series_title=series_title,
                    chapter_range=rng,
                    chapters_count=len(entries) or len(chunk),
                    thumb_path=thumb,
                )
            finally:
                if os.path.exists(zip_out):
                    try:
                        os.remove(zip_out)
                    except Exception:
                        pass
            if ok:
                to_complete = [
                    b["_input_file"]
                    for b in chunk
                    if b.get("_input_file") and os.path.dirname(os.path.abspath(b["_input_file"])).endswith("chapters")
                ]
                _move_to_completed(to_complete)
            else:
                all_ok = False
        if all_ok:
            all_nums = [
                int(b["chapter_range"])
                for b in deferred_bundles
                if str(b.get("chapter_range", "")).isdigit()
            ]
            rng_label = (
                f"{min(all_nums)}-{max(all_nums)}"
                if len(all_nums) > 1
                else (str(all_nums[0]) if all_nums else f"{len(deferred_bundles)} chapters")
            )
            try:
                notify_telegram_complete(
                    series_title=series_title,
                    chapter_range=rng_label,
                    details=f"Delivered {len(deferred_bundles)} chapters in ZIP pack(s)",
                )
            except Exception:
                pass
        return all_ok

    return False


def main():
    config = load_config()

    parser = argparse.ArgumentParser(description="Automated Audio-Only Novel Audiobook Pipeline.")
    parser.add_argument("-i", "--input", help="Path to a chapter ZIP/HTML/TXT file OR directory.")
    parser.add_argument("-s", "--speed", type=float, help="Speech speed multiplier.")
    parser.add_argument("-t", "--threads", type=int, help="Parallel TTS worker threads.")
    parser.add_argument("--chapters-per-video", "--chapters-per-batch", dest="chapters_per_batch", type=int, default=None, help="Chapters to combine per audio compilation.")
    parser.add_argument("--chapters-per-zip", type=int, default=None, help="Chapters per uncompressed ZIP bundle (default from config.json, 0 = upload loose per-chapter files).")
    parser.add_argument("--no-zip", action="store_const", const=0, dest="chapters_per_zip", help="Disable ZIP bundling and upload loose chapter files.")
    parser.add_argument("--upload-telegram", action="store_true", help="Also upload created multi-chapter ZIP bundles to Telegram.")
    parser.add_argument("--upload-target", "--target", "--dest", default=os.getenv("UPLOAD_TARGET") or config.get("upload_target", "hf"), choices=["hf", "huggingface", "telegram", "tg", "none", "patreon", "local"], help="Upload destination target.")
    parser.add_argument("--runner-id", type=int, default=int(os.environ.get("RUNNER_ID", "1")), help="Runner ID for parallel execution.")
    parser.add_argument("--batch-label", default=os.environ.get("BATCH_LABEL", ""), help="Batch label (e.g. 1/2).")
    parser.add_argument("--part", "--part-num", type=int, default=int(os.environ.get("RUNNER_PART") or os.environ.get("PART_NUM") or 0) or None, help="1-based part number for parallel runner slicing.")
    parser.add_argument("--total-parts", type=int, default=int(os.environ.get("TOTAL_PARTS", 0)) or None, help="Total parallel parts.")
    parser.add_argument("--force-tts", action="store_true", help="Force TTS synthesis even if matching audio exists.")
    parser.add_argument("--series-title", default="", help="Explicit series title override (e.g. 'Shadow Slave').")
    parser.add_argument("--package-zip", action="store_true", default=False, help="Also package HF bundle into a single ZIP archive instead of individual playable files.")
    parser.add_argument("--align", choices=["cadence", "whisper"], default=None, help="Subtitle alignment mode.")
    parser.add_argument("--expressions", action="store_true", dest="expressions", default=None, help="Enable S2.1 expression tags.")
    parser.add_argument("--no-expressions", action="store_false", dest="expressions", help="Disable S2.1 expression tags.")
    parser.add_argument("--master", action="store_true", dest="master_audio", default=None, help="Enable audio mastering.")
    parser.add_argument("--no-master", action="store_false", dest="master_audio", help="Disable audio mastering.")
    parser.add_argument("--no-sync", action="store_true", help="Skip triggering NovelsStream /api/ext/sync after HF upload.")
    # Backward-compatible no-op flags
    parser.add_argument("--audio-only", "--skip-video", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("-p", "--privacy", default="private", help=argparse.SUPPRESS)

    args = parser.parse_args()

    runner_id = args.runner_id
    batch_label = args.batch_label or ""
    os.environ["RUNNER_ID"] = str(runner_id)
    os.environ["BATCH_LABEL"] = str(batch_label)
    if getattr(args, "series_title", "").strip():
        os.environ["SERIES_TITLE"] = args.series_title.strip()

    speed = args.speed or config.get("speed", 1.0)
    threads = args.threads or config.get("threads", 16)
    upload_target = (args.upload_target or "hf").lower().strip()
    eff_cpz = int(config.get("chapters_per_zip", 50) if args.chapters_per_zip is None else max(0, args.chapters_per_zip))
    has_tg_creds = bool((os.getenv("TELEGRAM_BOT_TOKEN") or "").strip() and (os.getenv("TELEGRAM_CHAT_ID") or "").strip())
    upload_tg = bool(args.upload_telegram or has_tg_creds)
    use_zip_batch = bool(eff_cpz > 0 and upload_target in ("hf", "huggingface", "telegram", "tg"))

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

    chapter_by_chapter = bool(config.get("chapter_by_chapter", True))
    chapters_per_batch = (
        args.chapters_per_batch
        if args.chapters_per_batch is not None
        else (1 if chapter_by_chapter else (novel_cpv or config.get("chapters_per_batch") or config.get("chapters_per_video") or 1))
    )
    if chapters_per_batch == 1:
        print("[i] Chapter-by-chapter mode active: each chapter will be stored separately.", flush=True)

    input_path = args.input or "./chapters"
    uploaded_series_titles = []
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

        if part_num is not None and args.chapters_per_batch is None and not chapter_by_chapter:
            chapters_per_batch = len(files_to_process)

        batches = group_chapters_smartly(files_to_process, base_size=chapters_per_batch, exact=False)
        use_zip_batch = bool(use_zip_batch and len(files_to_process) > 1)
        print(f"[i] Formed {len(batches)} audio batch(es): {[len(b) for b in batches]} chapters per batch -> {upload_target.upper()}", flush=True)

        if chapters_per_batch == 1 and len(batches) > 1 and all(len(b) == 1 for b in batches):
            chapter_workers = min(len(batches), max(1, min(4, threads // 2 or 1)))
            print(f"[⚡] Processing {len(batches)} independent chapter(s) across {chapter_workers} parallel worker(s)...", flush=True)
            batch_files = [b[0] for b in batches]
            run_series = extract_series_title_from_chapters(batch_files)
            run_nums = sorted(extract_chapter_info_from_filename(f)[0] for f in batch_files)
            run_range = (
                f"{run_nums[0]}-{run_nums[-1]}"
                if run_nums and run_nums[0] != run_nums[-1]
                else (str(run_nums[0]) if run_nums else f"{len(batches)} chapters")
            )
            notify_job_start(
                run_series,
                f"{run_range} ({len(batches)} chapters)",
                runner_id=runner_id,
                batch_label=batch_label,
                reuse_existing=True,
            )

            def _run_one(item):
                b_idx, ch_file = item
                kwargs = dict(
                    threads=threads,
                    speed=speed,
                    upload_target=upload_target,
                    runner_id=runner_id,
                    batch_label=batch_label,
                    force_tts=args.force_tts,
                    package_zip=args.package_zip,
                    gen_flags=gen_flags,
                    manage_tracker=False,
                )
                if use_zip_batch:
                    kwargs["defer_upload"] = True
                return process_single_chapter(ch_file, **kwargs)

            deferred_bundles = []
            done_count = 0
            success_count = 0
            max_synth_pct = 75 if use_zip_batch else 95
            with concurrent.futures.ThreadPoolExecutor(max_workers=chapter_workers) as ch_pool:
                fut_map = {
                    ch_pool.submit(_run_one, (b_idx, b[0])): b[0]
                    for b_idx, b in enumerate(batches, start=1)
                }
                for fut in concurrent.futures.as_completed(fut_map):
                    done_count += 1
                    ch_file = fut_map[fut]
                    ch_done_num, _ = extract_chapter_info_from_filename(ch_file)
                    res = fut.result()
                    if isinstance(res, dict):
                        deferred_bundles.append(res)
                        success_count += 1
                    elif res:
                        uploaded_series_titles.append(extract_series_title_from_chapters([ch_file]))
                        success_count += 1
                    else:
                        print("[!] One chapter job reported failure.", flush=True)
                    pct = max(1, int((done_count / len(batches)) * max_synth_pct))
                    notify_progress(
                        1,
                        "TTS Synthesis & Mastering",
                        pct,
                        f"Chapters {done_count}/{len(batches)} ready (Ch {ch_done_num})",
                        force=(done_count == len(batches)),
                    )
            if use_zip_batch and deferred_bundles:
                notify_progress(
                    3,
                    f"Packaging & Uploading ZIPs ({upload_target.upper()})",
                    85,
                    f"{len(deferred_bundles)} chapters -> {eff_cpz}/ZIP",
                    force=True,
                )
                if _finalize_deferred_bundles(deferred_bundles, eff_cpz, upload_target, upload_tg):
                    uploaded_series_titles.extend(
                        b.get("series_title") or "" for b in deferred_bundles if b.get("series_title")
                    )
            elif not use_zip_batch and success_count > 0:
                if upload_target in ("hf", "huggingface"):
                    notify_hf_complete(series_title=run_series, chapter_range=run_range)
                elif upload_target in ("telegram", "tg"):
                    notify_telegram_complete(
                        series_title=run_series,
                        chapter_range=run_range,
                        details=f"Delivered {success_count}/{len(batches)} chapters to Telegram",
                    )
        else:
            deferred_single_bundles = []
            for b_idx, batch in enumerate(batches, start=1):
                print(f"\n▶ Starting Audio Batch {b_idx}/{len(batches)} ({len(batch)} chapters)...", flush=True)
                if len(batch) > 1:
                    if process_multi_chapter_compilation(
                        batch,
                        threads=threads,
                        speed=speed,
                        upload_target=upload_target,
                        runner_id=runner_id,
                        batch_label=batch_label,
                        part_num=part_num,
                        total_parts=total_parts,
                        force_tts=args.force_tts,
                        package_zip=args.package_zip or use_zip_batch,
                        gen_flags=gen_flags,
                    ):
                        uploaded_series_titles.append(extract_series_title_from_chapters(batch))
                else:
                    kwargs = dict(
                        threads=threads,
                        speed=speed,
                        upload_target=upload_target,
                        runner_id=runner_id,
                        batch_label=batch_label,
                        force_tts=args.force_tts,
                        package_zip=args.package_zip,
                        gen_flags=gen_flags,
                    )
                    if use_zip_batch:
                        kwargs["defer_upload"] = True
                    res = process_single_chapter(batch[0], **kwargs)
                    if isinstance(res, dict):
                        deferred_single_bundles.append(res)
                    elif res:
                        uploaded_series_titles.append(extract_series_title_from_chapters(batch))
            if use_zip_batch and deferred_single_bundles:
                if _finalize_deferred_bundles(deferred_single_bundles, eff_cpz, upload_target, upload_tg):
                    uploaded_series_titles.extend(
                        b.get("series_title") or "" for b in deferred_single_bundles if b.get("series_title")
                    )
    else:
        if process_single_chapter(
            input_path,
            threads=threads,
            speed=speed,
            upload_target=upload_target,
            runner_id=runner_id,
            batch_label=batch_label,
            force_tts=args.force_tts,
            package_zip=args.package_zip,
            gen_flags=gen_flags,
        ):
            uploaded_series_titles.append(extract_series_title_from_chapters([input_path]))

    if uploaded_series_titles:
        _ensure_series_assets_uploaded_on_hf(
            series_titles=uploaded_series_titles,
            upload_target=upload_target,
        )
        run_post_upload_sync(
            series_titles=uploaded_series_titles,
            upload_target=upload_target,
            no_sync=args.no_sync,
        )


if __name__ == "__main__":
    main()
