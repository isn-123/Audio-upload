#!/usr/bin/env python3
"""
telegram_uploader.py - Audio-First Telegram Uploader & Artifact Bundler.

Uploads audio, cover art, synchronized subtitles (.srt, .lrc, _subtitles.json),
and timelines to Telegram via Bot API (<=50MB) or Pyrogram MTProto (up to 2GB),
and packages clean releases into ./output/.
"""

import html
import json
import mimetypes
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import requests

from audio_utils import (
    embed_chapters_into_audio,
    embed_cover_in_audio,
    ensure_opus_audio,
    extract_chapters_timeline_from_subtitles,
    format_timestamp,
    generate_lrc_from_subtitles,
    generate_srt_from_subtitles,
    get_audio_duration,
)

embed_cover_in_mp3 = embed_cover_in_audio


def get_credentials(chat_id=None, token=None) -> tuple[str, str]:
    """Returns bot token and chat id from arguments or environment variables."""
    b_token = (token or os.getenv("TELEGRAM_BOT_TOKEN") or os.getenv("TG_BOT_TOKEN") or "").strip()
    c_id = (chat_id or os.getenv("TELEGRAM_CHAT_ID") or os.getenv("TG_CHAT_ID") or "").strip()
    return b_token, c_id


def get_mtproto_credentials() -> tuple[str, str]:
    """Returns (api_id, api_hash) for Pyrogram MTProto if configured."""
    api_id = (os.getenv("TELEGRAM_API_ID") or os.getenv("TG_API_ID") or "").strip()
    api_hash = (os.getenv("TELEGRAM_API_HASH") or os.getenv("TG_API_HASH") or "").strip()
    return api_id, api_hash


def run_async(coro):
    """Executes an async coroutine safely in synchronous contexts."""
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor() as pool:
            return pool.submit(asyncio.run, coro).result()
    return asyncio.run(coro)


def send_telegram_message(
    text: str,
    chat_id=None,
    token=None,
    parse_mode: str = "HTML",
    reply_markup: dict = None,
    disable_web_page_preview: bool = False,
) -> bool:
    """Sends a text message (optionally with inline keyboard buttons) to Telegram chat."""
    b_token, c_id = get_credentials(chat_id, token)
    if not b_token or not c_id:
        return False

    payload = {
        "chat_id": c_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": disable_web_page_preview,
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup

    cmd = [
        "curl",
        "-s",
        "-X",
        "POST",
        f"https://api.telegram.org/bot{b_token}/sendMessage",
        "-H",
        "Content-Type: application/json",
        "-d",
        json.dumps(payload),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and '"ok":true' in res.stdout


def send_telegram_photo(
    image_path: str,
    caption: str = "",
    chat_id=None,
    token=None,
    reply_markup: dict = None,
    parse_mode: str = "HTML",
) -> bool:
    """Sends a cover/thumbnail photo (with optional HTML caption & inline buttons) directly to Telegram."""
    if not image_path or not os.path.exists(image_path):
        return False
    b_token, c_id = get_credentials(chat_id, token)
    if not b_token or not c_id:
        return False

    data = {"chat_id": str(c_id)}
    if caption:
        data["caption"] = caption
        data["parse_mode"] = parse_mode
    if reply_markup:
        data["reply_markup"] = json.dumps(reply_markup)

    photo_to_send = image_path
    tmp_jpg_photo = None
    if image_path.lower().endswith(".webp"):
        try:
            from PIL import Image

            tmp_jpg_photo = os.path.join(tempfile.gettempdir(), f"ns_tgphoto_{os.getpid()}.jpg")
            with Image.open(image_path) as im:
                im.convert("RGB").save(tmp_jpg_photo, "JPEG", quality=90)
            photo_to_send = tmp_jpg_photo
        except Exception:
            photo_to_send = image_path

    photo_name = os.path.basename(photo_to_send)
    photo_mime = mimetypes.guess_type(photo_name)[0] or "image/jpeg"
    try:
        with open(photo_to_send, "rb") as fh:
            resp = requests.post(
                f"https://api.telegram.org/bot{b_token}/sendPhoto",
                data=data,
                files={"photo": (photo_name, fh, photo_mime)},
                timeout=120,
            )
        ok_flag = False
        try:
            body = resp.json()
            ok_flag = bool(isinstance(body, dict) and body.get("ok") is True)
        except Exception:
            ok_flag = '"ok":true' in str(getattr(resp, "text", "") or "")
        return int(getattr(resp, "status_code", 0) or 0) == 200 and ok_flag
    except Exception:
        return False
    finally:
        if tmp_jpg_photo and os.path.exists(tmp_jpg_photo):
            try:
                os.remove(tmp_jpg_photo)
            except Exception:
                pass


def bundle_to_output(
    video_path: str = None,
    cover_path: str = None,
    audio_path: str = None,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
) -> list:
    """
    Copies the complete audio release set (Audio, Cover, _subtitles.json, .srt, .lrc, _timeline.json)
    into ./output/ (and mirrors to /kaggle/working/output when running on Kaggle).
    """
    out_dir = os.path.abspath("./output")
    os.makedirs(out_dir, exist_ok=True)
    bundled = []

    def _safe_copy(src_path):
        if not src_path or not os.path.exists(src_path):
            return None
        dest_p = os.path.join(out_dir, os.path.basename(src_path))
        try:
            if os.path.abspath(src_path) != os.path.abspath(dest_p):
                shutil.copy2(src_path, dest_p)
            if dest_p not in bundled:
                bundled.append(dest_p)
            return dest_p
        except Exception as e:
            print(f"[!] Warning bundling {src_path}: {e}", flush=True)
            return None

    anchor = audio_path or video_path
    base = os.path.splitext(anchor)[0] if anchor else None

    for item in [audio_path, cover_path, subtitles_path, srt_path, lrc_path, timeline_path, video_path]:
        if item:
            _safe_copy(item)

    if base:
        if not cover_path:
            for cand in [f"{base}_cover.webp", f"{base}_cover.jpg", f"{base}_thumb.webp", f"{base}_thumb.jpg"]:
                if os.path.exists(cand):
                    _safe_copy(cand)
                    break
        if not subtitles_path and os.path.exists(f"{base}_subtitles.json"):
            _safe_copy(f"{base}_subtitles.json")
        if not srt_path:
            for cand in [f"{base}_subtitles.srt", f"{base}.srt"]:
                if os.path.exists(cand):
                    _safe_copy(cand)
                    break
        if not lrc_path:
            for cand in [f"{base}_subtitles.lrc", f"{base}.lrc"]:
                if os.path.exists(cand):
                    _safe_copy(cand)
                    break
        if not timeline_path and os.path.exists(f"{base}_timeline.json"):
            _safe_copy(f"{base}_timeline.json")

    if os.path.exists("/kaggle/working"):
        kaggle_out = "/kaggle/working/output"
        os.makedirs(kaggle_out, exist_ok=True)
        for f in bundled:
            try:
                shutil.copy2(f, os.path.join(kaggle_out, os.path.basename(f)))
            except Exception:
                pass

    print(
        f"[✓] Bundled {len(bundled)} file(s) into '{out_dir}': {[os.path.basename(f) for f in bundled]}",
        flush=True,
    )
    return bundled


def upload_via_pyrogram(
    filepath: str,
    caption: str = "",
    chat_id=None,
    token=None,
    thumb_path: str = None,
    as_audio: bool = False,
    title: str = None,
    performer: str = None,
) -> bool:
    """Uploads files up to 2GB to Telegram via Pyrogram MTProto."""
    api_id, api_hash = get_mtproto_credentials()
    b_token, c_id = get_credentials(chat_id, token)
    if not api_id or not api_hash or not b_token or not c_id:
        return False
    try:
        from pyrogram import Client
    except ImportError:
        return False

    try:
        api_id_int = int(api_id)
    except ValueError:
        return False

    chat_target = int(c_id) if c_id.lstrip("-").isdigit() else c_id
    ext = os.path.splitext(filepath)[1].lower()

    async def _send():
        async with Client(
            "tg_bot_session",
            api_id=api_id_int,
            api_hash=api_hash,
            bot_token=b_token,
            in_memory=True,
        ) as app:
            valid_thumb = thumb_path if (thumb_path and os.path.exists(thumb_path)) else None
            if as_audio or ext in (".mp3", ".opus", ".wav", ".m4a", ".flac"):
                kwargs = {"chat_id": chat_target, "audio": filepath, "caption": caption, "thumb": valid_thumb}
                if title:
                    kwargs["title"] = title
                if performer:
                    kwargs["performer"] = performer
                await app.send_audio(**kwargs)
            elif ext in (".jpg", ".jpeg", ".png", ".webp"):
                await app.send_photo(chat_id=chat_target, photo=filepath, caption=caption)
            else:
                await app.send_document(chat_id=chat_target, document=filepath, caption=caption, thumb=valid_thumb)

    try:
        run_async(_send())
        print(f"[✓] [Pyrogram] Delivered '{os.path.basename(filepath)}' to Telegram!", flush=True)
        return True
    except Exception as e:
        print(f"[!] Pyrogram upload error: {e}", flush=True)
        return False


def send_telegram_file(
    filepath: str,
    caption: str = "",
    chat_id=None,
    token=None,
    thumb_path: str = None,
    title: str = None,
    performer: str = None,
) -> bool:
    """Sends a file to Telegram via Bot API (<=50MB) or Pyrogram MTProto (>50MB)."""
    if not filepath or not os.path.exists(filepath):
        return False

    b_token, c_id = get_credentials(chat_id, token)
    if not b_token or not c_id:
        return False

    file_bytes = os.path.getsize(filepath)
    file_mb = round(file_bytes / (1024 * 1024), 2)
    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()
    MAX_BOT_API_SIZE = 50 * 1024 * 1024

    if file_bytes > MAX_BOT_API_SIZE:
        print(f"[i] File '{filename}' is {file_mb} MB (>50MB Bot API limit). Trying Pyrogram MTProto...", flush=True)
        if upload_via_pyrogram(
            filepath,
            caption=caption,
            chat_id=c_id,
            token=b_token,
            thumb_path=thumb_path,
            title=title,
            performer=performer,
        ):
            return True
        return False

    if ext in (".mp3", ".opus", ".wav", ".m4a", ".flac"):
        endpoint, file_field = "sendAudio", "audio"
    else:
        endpoint, file_field = "sendDocument", "document"

    data = {"chat_id": str(c_id)}
    if caption:
        data["caption"] = caption
        data["parse_mode"] = "HTML"
    if endpoint == "sendAudio":
        if title:
            data["title"] = title
        if performer:
            data["performer"] = performer

    main_mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    opened_files = []
    try:
        f_main = open(filepath, "rb")
        opened_files.append(f_main)
        files = {file_field: (filename, f_main, main_mime)}

        if thumb_path and os.path.exists(thumb_path):
            thumb_name = os.path.basename(thumb_path)
            thumb_mime = mimetypes.guess_type(thumb_name)[0] or "image/jpeg"
            f_thumb = open(thumb_path, "rb")
            opened_files.append(f_thumb)
            # Send clean safe filename for Telegram thumb multipart header while preserving content
            safe_thumb_name = "thumb" + (os.path.splitext(thumb_name)[1].lower() or ".jpg")
            files["thumb"] = (safe_thumb_name, f_thumb, thumb_mime)

        resp = requests.post(
            f"https://api.telegram.org/bot{b_token}/{endpoint}",
            data=data,
            files=files,
            timeout=180,
        )
        ok_flag = False
        try:
            body = resp.json()
            ok_flag = bool(isinstance(body, dict) and body.get("ok") is True)
        except Exception:
            ok_flag = '"ok":true' in str(getattr(resp, "text", "") or "")
        if int(getattr(resp, "status_code", 0) or 0) == 200 and ok_flag:
            print(f"[✓] Delivered '{filename}' ({file_mb} MB) to Telegram!", flush=True)
            return True
        err_preview = str(getattr(resp, "text", "") or "").strip()[:300]
        print(f"[!] Telegram upload failed (HTTP {getattr(resp, 'status_code', '?')}): {err_preview}", flush=True)
        return False
    except Exception as exc:
        print(f"[!] Telegram upload exception for '{filename}': {exc}", flush=True)
        return False
    finally:
        for fh in opened_files:
            try:
                fh.close()
            except Exception:
                pass


def create_subtitles_pack_zip(
    base_path: str,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
) -> str:
    """Bundles existing subtitle/timeline companions into a single compact ZIP archive."""
    items = [p for p in (srt_path, lrc_path, subtitles_path, timeline_path) if p and os.path.exists(p)]
    if not items:
        return ""
    zip_path = f"{base_path}_subtitles_pack.zip"
    try:
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in items:
                zf.write(item, arcname=os.path.basename(item))
        return zip_path
    except Exception as e:
        print(f"[!] Failed to create subtitles zip pack: {e}", flush=True)
        return ""


def send_audio_bundle(
    audio_path: str,
    cover_path: str = None,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
    caption: str = "",
    title: str = "",
    series_title: str = "",
    chapter_range: str = "",
    try_hf_fallback: bool = True,
    author: str = "",
    duration_str: str = "",
) -> bool:
    """
    Delivers complete audio release bundle (cover card, tagged audio track,
    and compacted subtitle zip pack) to Telegram and ./output/.
    """
    bundle_to_output(
        cover_path=cover_path,
        audio_path=audio_path,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
    )

    b_token, c_id = get_credentials()
    if not b_token or not c_id:
        print("[i] Telegram credentials not set; release saved in ./output/.", flush=True)
        return False

    if not audio_path or not os.path.exists(audio_path):
        return False

    aud_mb = round(os.path.getsize(audio_path) / (1024 * 1024), 2)
    safe_series = html.escape(str(series_title or "Audiobook"))
    safe_title = html.escape(str(title or os.path.basename(audio_path)))
    dur_suffix = f"  ·  ⏱️ {html.escape(duration_str)}" if duration_str else ""

    if cover_path and os.path.exists(cover_path):
        cover_cap = (
            f"🎧 <b>{safe_title}</b>\n"
            f"📖 {safe_series}\n"
            f"📦 {aud_mb} MB{dur_suffix}"
        )
        send_telegram_photo(cover_path, caption=cover_cap, chat_id=c_id, token=b_token)

    track_title = title or chapter_range or os.path.splitext(os.path.basename(audio_path))[0]
    track_performer = f"{series_title} · {author}" if (series_title and author and author != "Unknown Writer") else (series_title or "Audiobook")
    aud_cap = caption or f"🎧 <b>{safe_title}</b> · 📦 {aud_mb} MB{dur_suffix}"
    delivered = send_telegram_file(
        audio_path,
        caption=aud_cap,
        chat_id=c_id,
        token=b_token,
        thumb_path=cover_path,
        title=track_title,
        performer=track_performer,
    )

    base_stem = os.path.splitext(audio_path)[0]
    pack_zip = create_subtitles_pack_zip(
        base_stem,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
    )
    if pack_zip and os.path.exists(pack_zip):
        send_telegram_file(
            pack_zip,
            caption="🗂️ <b>Subtitles & Metadata Pack</b> (SRT · LRC · JSON)",
            chat_id=c_id,
            token=b_token,
        )

    if not delivered and try_hf_fallback and os.getenv("HF_TOKEN"):
        print("[i] Audio >50MB without MTProto; routing through Hugging Face fallback...", flush=True)
        try:
            from hf_uploader import upload_bundle_to_hf

            folder = os.getenv("HF_FOLDER") or series_title.strip()
            res = upload_bundle_to_hf(
                cover_path=cover_path,
                audio_path=audio_path,
                subtitles_path=subtitles_path,
                srt_path=srt_path,
                lrc_path=lrc_path,
                timeline_path=timeline_path,
                path_in_repo=folder,
                series_title=series_title,
                chapter_range=chapter_range,
                package_as_zip=False,
            )
            aud_rec = res.get("audio") or {}
            dl_url = aud_rec.get("download_url", "")
            if dl_url:
                buttons = [[{"text": f"🎧 Download Audio ({aud_mb} MB)", "url": dl_url}]]
                buttons.append([{"text": "🌐 Open Web Player", "url": "https://huggingface.co/spaces/ausable14/novels-stream"}])
                send_telegram_message(
                    f"🎧 <b>Audiobook Ready (&gt;50 MB Fallback)</b>\n"
                    f"📖 {safe_series} · Chapters {html.escape(str(chapter_range))}",
                    chat_id=c_id,
                    token=b_token,
                    reply_markup={"inline_keyboard": buttons},
                    disable_web_page_preview=True,
                )
                return True
        except Exception as exc:
            print(f"[!] HF fallback failed: {exc}", flush=True)

    return delivered


send_telegram_bundle = send_audio_bundle


def prepare_audio_metadata_and_companions(
    audio_path: str,
    cover_path: str = None,
    subtitles_path: str = None,
    chapters_timeline: list = None,
    series_title: str = "",
    chapter_range: str = "",
) -> dict:
    """
    Ensures subtitle companions (.srt, .lrc) are generated, chapter markers are
    embedded FIRST, and cover art + LRC + transcript are embedded SECOND.
    Returns paths dict: `{"audio": ..., "srt": ..., "lrc": ..., "timeline": ...}`.
    """
    if not audio_path or not os.path.exists(audio_path):
        return {}

    if not chapters_timeline and subtitles_path and os.path.exists(subtitles_path):
        try:
            with open(subtitles_path, "r", encoding="utf-8") as sf:
                r_subs = json.load(sf)
            a_dur = get_audio_duration(audio_path) or 0.0
            chapters_timeline = extract_chapters_timeline_from_subtitles(r_subs, a_dur, default_title=chapter_range)
        except Exception as cte:
            print(f"[!] Notice extracting chapter timeline: {cte}", flush=True)

    if not chapters_timeline:
        a_dur = get_audio_duration(audio_path) or 0.0
        chapters_timeline = [{"number": 1, "title": chapter_range or series_title, "start": 0.0, "end": a_dur}]

    # 1. Embed FFmpeg chapter markers FIRST (so -map_metadata never clobbers Mutagen cover/lyrics)
    embed_chapters_into_audio(
        audio_path=audio_path,
        chapters_timeline=chapters_timeline,
        series_title=series_title,
        compilation_title=f"{series_title} - Chapters {chapter_range}" if chapter_range else series_title,
    )

    # 2. Generate .srt & .lrc companions
    subtitles_text = ""
    lyrics_lrc = ""
    srt_path = None
    lrc_path = None
    if subtitles_path and os.path.exists(subtitles_path):
        try:
            with open(subtitles_path, "r", encoding="utf-8") as sf:
                raw_subs = json.load(sf)
            base_sub = os.path.splitext(subtitles_path)[0]
            srt_path = f"{base_sub}.srt"
            lrc_path = f"{base_sub}.lrc"
            generate_srt_from_subtitles(raw_subs, srt_path)
            lyrics_lrc = generate_lrc_from_subtitles(raw_subs, lrc_path)
            subtitles_text = "\n".join([item.get("text", "") for item in raw_subs if item.get("text")])
        except Exception as se:
            print(f"[!] Notice preparing subtitles: {se}", flush=True)

    # 3. Embed cover art + synced LRC + transcript LAST
    embed_cover_in_audio(
        audio_path=audio_path,
        cover_path=cover_path if (cover_path and os.path.exists(cover_path)) else None,
        title=f"{series_title} - Chapters {chapter_range}" if chapter_range else series_title,
        artist=series_title,
        album=series_title,
        subtitles_text=subtitles_text[:65000] if subtitles_text else "",
        lyrics_lrc=lyrics_lrc[:65000] if lyrics_lrc else "",
    )

    return {
        "audio": audio_path,
        "srt": srt_path,
        "lrc": lrc_path,
        "chapters_timeline": chapters_timeline,
    }


def send_zip_bundle_to_telegram(
    zip_path: str,
    series_title: str = "",
    chapter_range: str = "",
    chapters_count: int = 0,
    thumb_path: str = None,
    hf_dl_url: str = "",
    caption_extra: str = "",
    chat_id=None,
    token=None,
) -> bool:
    """
    Uploads a bundled multi-chapter ZIP archive directly to Telegram (via Bot API <=50MB
    or Pyrogram MTProto <=2GB) and posts an inline web/download fallback card if Pyrogram
    MTProto credentials are unavailable for large ZIPs.
    """
    if not zip_path or not os.path.exists(zip_path):
        return False

    b_token, c_id = get_credentials(chat_id, token)
    if not b_token or not c_id:
        return False

    zip_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
    safe_series = html.escape(str(series_title or "Audiobook"))
    safe_range = html.escape(str(chapter_range or ""))
    ch_label = f"Chapters {safe_range}" if safe_range else "Bundle"
    cnt_str = f" · {int(chapters_count)} chapters" if chapters_count else ""
    cap = (
        f"🗂️ <b>{safe_series} — {ch_label}</b>\n"
        f"📦 {zip_mb} MB (Uncompressed ZIP Pack{cnt_str})"
    )
    if caption_extra:
        cap += f"\n{caption_extra}"

    tg_thumb = thumb_path
    tmp_jpg_thumb = None
    if thumb_path and os.path.exists(thumb_path) and not thumb_path.lower().endswith((".jpg", ".jpeg")):
        try:
            from PIL import Image
            tmp_jpg_thumb = os.path.join(tempfile.gettempdir(), f"ns_tgthumb_{os.getpid()}.jpg")
            with Image.open(thumb_path) as im:
                im.convert("RGB").resize((320, int(320 * im.height / max(1, im.width))), Image.Resampling.LANCZOS).save(tmp_jpg_thumb, "JPEG", quality=85)
            tg_thumb = tmp_jpg_thumb
        except Exception:
            tg_thumb = None

    try:
        delivered = send_telegram_file(
            zip_path,
            caption=cap[:1024],
            chat_id=c_id,
            token=b_token,
            thumb_path=tg_thumb,
        )
    finally:
        if tmp_jpg_thumb and os.path.exists(tmp_jpg_thumb):
            try:
                os.remove(tmp_jpg_thumb)
            except Exception:
                pass

    if not delivered and hf_dl_url:
        buttons = [
            [{"text": f"📦 Download {ch_label} ZIP ({zip_mb} MB)", "url": hf_dl_url}],
            [{"text": "🌐 Web Player", "url": "https://novelstream.site"}],
        ]
        skip_reason = (
            "&gt;50 MB without MTProto"
            if zip_mb > 49.5
            else "Telegram Bot API upload failed — download directly from HF below"
        )
        return send_telegram_message(
            cap + f"\n<i>Direct Telegram upload skipped ({skip_reason}).</i>",
            chat_id=c_id,
            token=b_token,
            reply_markup={"inline_keyboard": buttons},
            disable_web_page_preview=True,
        )
    return delivered


def notify_patreon_ready(
    novel_title: str,
    chapter_range: str,
    filepath: str,
    cover_path: str = None,
    audio_path: str = None,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
) -> bool:
    """Bundles audio release to ./output/ and optionally notifies Telegram for local/Patreon mode."""
    target_audio = audio_path or filepath
    bundle_to_output(
        cover_path=cover_path,
        audio_path=target_audio,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
    )

    b_token, c_id = get_credentials()
    if not b_token or not c_id:
        return True

    if cover_path and os.path.exists(cover_path):
        send_telegram_photo(
            cover_path,
            caption=f"🎨 <b>Cover Art Ready:</b>\n📖 {novel_title} - Chapters {chapter_range}",
            chat_id=c_id,
            token=b_token,
        )
    filename = os.path.basename(target_audio) if target_audio else "audiobook"
    file_mb = round(os.path.getsize(target_audio) / (1024 * 1024), 2) if (target_audio and os.path.exists(target_audio)) else 0
    msg = (
        f"🎉 <b>Local / Patreon Audiobook Bundle Ready!</b>\n\n"
        f"📖 <b>Novel:</b> {novel_title}\n"
        f"🎯 <b>Chapters:</b> {chapter_range}\n"
        f"🎵 <b>Audio:</b> <code>{filename}</code> ({file_mb} MB)\n\n"
        f"✅ <b>Saved complete audio + cover + synced subtitles in <code>./output/</code>!</b>"
    )
    return send_telegram_message(msg, chat_id=c_id, token=b_token, parse_mode="HTML")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 telegram_uploader.py <filepath> [caption]")
        sys.exit(1)
    send_telegram_file(sys.argv[1], caption=sys.argv[2] if len(sys.argv) > 2 else "")
