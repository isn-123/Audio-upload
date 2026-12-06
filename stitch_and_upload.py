#!/usr/bin/env python3
"""
Audio-Only Multi-Runner Stitcher & Master Uploader.
Downloads pre-synthesized audio parts, timelines, subtitles, and cover art from Hugging Face
(ausable14/DB), concatenates audio losslessly with FFmpeg (-c copy), offsets timelines & subtitles,
embeds chapter markers + cover + LRC, and publishes the master audiobook release.
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile

from audio_utils import (
    format_timestamp,
    get_audio_duration,
    load_config,
    stitch_audio,
)
from audiobook_generator import generate_cover_image
from generate_and_upload import dispatch_upload
from hf_uploader import analyze_chapter_coverage, fetch_hf_db_records
from telegram_tracker import notify_job_start, notify_progress
from telegram_uploader import prepare_audio_metadata_and_companions, send_telegram_message
from trigger_novels_stream_sync import run_post_upload_sync

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:
    HfApi = None
    hf_hub_download = None


def extract_chapter_or_part_number(filename: str) -> tuple:
    base = os.path.basename(filename)
    m_range = re.search(r"Chapters?\s*(\d+)[-_](\d+)", base, re.I)
    if m_range:
        return (int(m_range.group(1)), int(m_range.group(2)))
    m_single = re.search(r"Chapter\s*(\d+)", base, re.I)
    if m_single:
        ch = int(m_single.group(1))
        return (ch, ch)
    m_part = re.search(r"Part\s*(\d+)", base, re.I)
    if m_part:
        p = int(m_part.group(1))
        return (p, p)
    digits = re.findall(r"\d+", base)
    if digits:
        d = int(digits[0])
        return (d, d)
    return (999999, 999999)


def extract_part_number(filename: str) -> int:
    return extract_chapter_or_part_number(filename)[0]


def parse_chapter_range(range_str: str) -> tuple:
    if not range_str:
        return (None, None)
    nums = re.findall(r"\d+", range_str)
    if len(nums) >= 2:
        return (int(nums[0]), int(nums[1]))
    if len(nums) == 1:
        return (int(nums[0]), int(nums[0]))
    return (None, None)


def is_part_matching_range(filename: str, start_ch: int, end_ch: int) -> bool:
    if start_ch is None or end_ch is None:
        return True
    f_start, f_end = extract_chapter_or_part_number(filename)
    if f_start != 999999:
        return not (f_end < start_ch or f_start > end_ch)
    return True


def check_hf_chapter_gaps(novel_name: str, target_chapter_range: str, repo_id: str = None, token: str = None) -> tuple:
    req_start, req_end = parse_chapter_range(target_chapter_range)
    if req_start is None or req_end is None:
        return (True, [], [], [])
    records = fetch_hf_db_records(novel_name=novel_name, repo_id=repo_id, token=token)
    analysis = analyze_chapter_coverage(records, novel_name=novel_name, target_start=req_start, target_end=req_end)
    return (analysis["is_complete"], analysis["covered_chapters"], analysis["missing_spans"], records)


def render_missing_chapter_gaps(novel_name: str, missing_spans: list, chapters_per_zip: int = 10) -> bool:
    """Synthesizes any missing chapter spans in audio-only mode and stages them to HF."""
    engine_dir = os.path.dirname(os.path.abspath(__file__))
    extract_script = os.path.join(engine_dir, "extract_novel_chapters.py")
    gen_script = os.path.join(engine_dir, "generate_and_upload.py")

    for s_start, s_end in missing_spans:
        curr = s_start
        while curr <= s_end:
            chunk_end = min(curr + chapters_per_zip - 1, s_end)
            chunk_range = f"{curr}-{chunk_end}" if curr != chunk_end else f"{curr}"
            chunk_count = chunk_end - curr + 1

            chapters_dir = os.path.abspath("./chapters")
            os.makedirs(chapters_dir, exist_ok=True)
            for f in glob.glob(os.path.join(chapters_dir, "*")):
                if os.path.isfile(f):
                    try:
                        os.remove(f)
                    except Exception:
                        pass

            res_ext = subprocess.run([
                sys.executable, "-u", extract_script,
                "--novel", novel_name, "--chapters", chunk_range, "--count", str(chunk_count),
            ])
            if res_ext.returncode != 0:
                return False

            res_gen = subprocess.run([
                sys.executable, "-u", gen_script,
                "-i", chapters_dir, "--upload-target", "hf",
                "--chapters-per-batch", str(chunk_count),
            ])
            if res_gen.returncode != 0:
                return False
            curr = chunk_end + 1
    return True


def download_hf_audio_parts(
    novel_name: str = None,
    chapter_range: str = None,
    repo_id: str = None,
    token: str = None,
    target_dir: str = "./hf_downloaded_parts",
) -> tuple:
    """Downloads matching audio parts, cover art, timelines, and subtitle JSONs from Hugging Face."""
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    if hf_hub_download is None:
        raise ImportError("huggingface_hub package is not installed.")

    os.makedirs(target_dir, exist_ok=True)
    start_ch, end_ch = parse_chapter_range(chapter_range)
    records = fetch_hf_db_records(novel_name=novel_name, repo_id=repo_id, token=token)
    if not records:
        return ([], None, [], [])

    matched_zips, matched_audios, cover_cands, timeline_cands, sub_cands = [], [], [], [], []
    clean_novel = re.sub(r"[\s_-]+", "", novel_name.lower()) if novel_name else ""

    for r in records:
        orig = r.get("original_name", "")
        orig_lower = orig.lower()
        role = r.get("role", "")
        if clean_novel:
            orig_clean = re.sub(r"[\s_-]+", "", orig_lower)
            path_clean = re.sub(r"[\s_-]+", "", r.get("path", "").lower())
            r_series = re.sub(r"[\s_-]+", "", r.get("series", "").lower())
            if clean_novel not in orig_clean and clean_novel not in path_clean and clean_novel not in r_series:
                continue
        if "_master_" in orig_lower:
            continue

        if orig_lower.endswith((".jpg", ".png", ".webp")) and ("cover" in orig_lower or "thumb" in orig_lower or role == "cover"):
            cover_cands.append(r)
        elif orig_lower.endswith("_timeline.json") and is_part_matching_range(orig, start_ch, end_ch):
            timeline_cands.append(r)
        elif orig_lower.endswith("_subtitles.json") and is_part_matching_range(orig, start_ch, end_ch):
            sub_cands.append(r)
        elif (role == "chapter_zip" or orig_lower.endswith(".zip")) and is_part_matching_range(orig, start_ch, end_ch):
            matched_zips.append(r)
        elif orig_lower.endswith((".opus", ".mp3", ".m4a", ".wav")) and is_part_matching_range(orig, start_ch, end_ch):
            matched_audios.append(r)

    downloaded_audios, downloaded_timelines, downloaded_subs = [], [], []
    best_cover = None

    for zr in sorted(matched_zips, key=lambda r: extract_chapter_or_part_number(r.get("original_name", ""))):
        try:
            cached_zip = hf_hub_download(repo_id=repo_id, filename=zr["path"], repo_type="dataset", token=token)
            sub_dir = os.path.join(target_dir, os.path.splitext(zr.get("original_name", "part.zip"))[0])
            os.makedirs(sub_dir, exist_ok=True)
            with zipfile.ZipFile(cached_zip, "r") as zf:
                zf.extractall(sub_dir)
            for root, _, files in os.walk(sub_dir):
                for f in files:
                    fl = f.lower()
                    fp = os.path.abspath(os.path.join(root, f))
                    if fl.endswith((".opus", ".mp3", ".m4a", ".wav")) and "_master_" not in fl:
                        downloaded_audios.append(fp)
                    elif fl.endswith("_timeline.json"):
                        downloaded_timelines.append(fp)
                    elif fl.endswith("_subtitles.json"):
                        downloaded_subs.append(fp)
                    elif not best_cover and fl.endswith((".jpg", ".png", ".webp")) and ("cover" in fl or "thumb" in fl):
                        best_cover = fp
        except Exception as ze:
            print(f"[!] Failed unpacking ZIP {zr.get('original_name')}: {ze}")

    for r in matched_audios:
        orig = r.get("original_name", "")
        if not any(os.path.basename(p) == orig for p in downloaded_audios):
            try:
                cp = hf_hub_download(repo_id=repo_id, filename=r["path"], repo_type="dataset", token=token)
                dest = os.path.abspath(os.path.join(target_dir, orig))
                shutil.copy2(cp, dest)
                downloaded_audios.append(dest)
            except Exception as exc:
                print(f"[!] Failed downloading {orig}: {exc}")

    if not best_cover and cover_cands:
        try:
            cp = hf_hub_download(repo_id=repo_id, filename=cover_cands[0]["path"], repo_type="dataset", token=token)
            dest = os.path.abspath(os.path.join(target_dir, cover_cands[0].get("original_name", "cover.jpg")))
            shutil.copy2(cp, dest)
            best_cover = dest
        except Exception:
            pass

    for r, dest_list in [(x, downloaded_timelines) for x in timeline_cands] + [(x, downloaded_subs) for x in sub_cands]:
        orig = r.get("original_name", "")
        if not any(os.path.basename(p) == orig for p in dest_list):
            try:
                cp = hf_hub_download(repo_id=repo_id, filename=r["path"], repo_type="dataset", token=token)
                dest = os.path.abspath(os.path.join(target_dir, orig))
                shutil.copy2(cp, dest)
                dest_list.append(dest)
            except Exception:
                pass

    unique_auds = {}
    for ap in downloaded_audios:
        k = extract_chapter_or_part_number(ap)
        sz = os.path.getsize(ap) if os.path.exists(ap) else 0
        if k not in unique_auds or sz > unique_auds[k][0]:
            unique_auds[k] = (sz, ap)

    sorted_audios = [unique_auds[k][1] for k in sorted(unique_auds.keys())]
    return (sorted_audios, best_cover, downloaded_timelines, downloaded_subs)


def merge_master_timelines_and_subtitles(audio_parts: list, timeline_files: list, subtitle_files: list) -> tuple[list, list, list]:
    """Offsets per-part timelines and subtitles against exact measured audio part durations."""
    timestamps = []
    master_timeline = []
    master_subs = []
    curr_offset = 0.0

    tl_map = {}
    for tf in timeline_files or []:
        try:
            with open(tf, "r", encoding="utf-8") as f:
                data = json.load(f)
            base = os.path.splitext(os.path.basename(tf))[0].replace("_timeline", "")
            tl_map[base] = data
        except Exception:
            pass

    sub_map = {}
    for sf in subtitle_files or []:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
            base = os.path.splitext(os.path.basename(sf))[0].replace("_subtitles", "")
            sub_map[base] = data
        except Exception:
            pass

    for idx, ap in enumerate(audio_parts, start=1):
        ap_dur = get_audio_duration(ap) or 0.0
        ap_base = os.path.splitext(os.path.basename(ap))[0]

        matched_tl = next((v for k, v in tl_map.items() if k in ap_base or ap_base in k), None)
        if matched_tl:
            for ch in matched_tl:
                c_start = curr_offset + float(ch.get("start", 0.0))
                c_end = curr_offset + float(ch.get("end", 0.0))
                c_disp = ch.get("display_name") or f"Chapter {ch.get('number') or idx}"
                timestamps.append(f"{format_timestamp(c_start)} {c_disp}")
                master_timeline.append({
                    "number": ch.get("number"),
                    "title": ch.get("title", ""),
                    "display_name": c_disp,
                    "start": round(c_start, 3),
                    "end": round(c_end, 3),
                })
        else:
            timestamps.append(f"{format_timestamp(curr_offset)} Part {idx}")
            master_timeline.append({
                "number": idx,
                "title": f"Part {idx}",
                "display_name": f"Part {idx}",
                "start": round(curr_offset, 3),
                "end": round(curr_offset + ap_dur, 3),
            })

        matched_subs = next((v for k, v in sub_map.items() if k in ap_base or ap_base in k), None)
        if matched_subs:
            for item in matched_subs:
                master_subs.append({
                    "text": item["text"],
                    "start": round(float(item["start"]) + curr_offset, 3),
                    "end": round(float(item["end"]) + curr_offset, 3),
                    "chapter": item.get("chapter"),
                    "chapter_title": item.get("chapter_title", ""),
                })

        curr_offset += ap_dur

    return timestamps, master_timeline, master_subs


def check_and_auto_stitch(
    novel_name: str,
    full_chapter_range: str,
    total_parts: int,
    final_upload_target: str = "hf",
    privacy_status: str = "private",
    repo_id: str = None,
    token: str = None,
    playlist_name: str = None,
    runner_part: int = None,
) -> bool:
    """Checks if all parallel parts are on HF; if last runner, triggers stitch_only runner (CPU)."""
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    if not total_parts or total_parts <= 1:
        return False

    records = fetch_hf_db_records(novel_name=novel_name, repo_id=repo_id, token=token)
    if not records:
        return False

    start_ch, end_ch = parse_chapter_range(full_chapter_range)
    clean_novel = re.sub(r"[\s_-]+", "", novel_name.lower()) if novel_name else ""
    for r in records:
        orig = r.get("original_name", "")
        if "_master_" in orig.lower() and orig.lower().endswith((".opus", ".mp3")):
            if not clean_novel or clean_novel in re.sub(r"[\s_-]+", "", orig.lower()):
                if not full_chapter_range or is_part_matching_range(orig, start_ch, end_ch):
                    print(f"[✓] Master audio already exists on HF ({orig}). Skipping stitch.", flush=True)
                    return True

    is_complete, covered, missing_spans, _ = check_hf_chapter_gaps(novel_name, full_chapter_range, repo_id, token)
    if not is_complete and missing_spans and runner_part and runner_part < total_parts:
        print(f"[i] {len(covered)} chapters ready on HF; waiting for remaining runner(s) ({missing_spans}).", flush=True)
        return False

    stitcher_runner_id = total_parts + 1
    notify_progress(2, "All Audio Parts Ready", 95, f"Dispatching Master Stitcher Runner #{stitcher_runner_id}...", force=True)

    trigger_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trigger_kaggle.py")
    res = subprocess.run([
        sys.executable, "-u", trigger_script,
        "--runner-id", str(stitcher_runner_id),
        "--mode", "stitch_only",
        "--novel", novel_name or "",
        "--chapters", full_chapter_range or "",
        "--upload-target", final_upload_target,
    ])
    return res.returncode == 0


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description="Audio-Only Multi-Runner Stitcher & Master Uploader.")
    parser.add_argument("--hf-fetch", action="store_true", help="Fetch audio parts from Hugging Face repo.")
    parser.add_argument("--novel", "--series-title", help="Series or novel name.")
    parser.add_argument("--chapters", help="Target chapter range (e.g. '81-120').")
    parser.add_argument("--parts", nargs="+", help="Explicit list of local audio part files.")
    parser.add_argument("--dir", default=".", help="Local directory to scan for audio parts.")
    parser.add_argument("-o", "--output", help="Output path for stitched master audio.")
    parser.add_argument("-c", "--cover", help="Cover image path.")
    parser.add_argument("--upload-target", "--target", default=os.getenv("UPLOAD_TARGET") or config.get("upload_target", "hf"), choices=["hf", "huggingface", "telegram", "tg", "none", "patreon", "local"], help="Upload destination target.")
    parser.add_argument("--chapters-per-zip", type=int, default=10, help="Batch size when auto-filling missing gaps.")
    parser.add_argument("--clean-after", action="store_true", help="Remove downloaded parts temp dir after upload.")
    parser.add_argument("--hf-repo", default=os.getenv("HF_REPO", "ausable14/DB"), help="Hugging Face dataset repo.")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"), help="Hugging Face token.")
    parser.add_argument("--no-sync", action="store_true", help="Skip triggering NovelsStream /api/ext/sync after HF upload.")
    parser.add_argument("-p", "--privacy", default="private", help=argparse.SUPPRESS)
    parser.add_argument("--playlist-name", help=argparse.SUPPRESS)
    args = parser.parse_args()

    audio_parts, hf_cover, timeline_files, subtitle_files = [], None, [], []
    temp_dir = os.path.abspath("./hf_downloaded_parts")

    if args.hf_fetch:
        req_start, req_end = parse_chapter_range(args.chapters)
        if req_start is not None and req_end is not None:
            is_complete, covered, missing_spans, _ = check_hf_chapter_gaps(args.novel, args.chapters, args.hf_repo, args.hf_token)
            if not is_complete and missing_spans:
                send_telegram_message(
                    f"⚠️ <b>Auto-Stitch Gap Warning:</b>\n"
                    f"📖 {args.novel} ({args.chapters}) — missing {missing_spans}. Synthesizing gaps in audio-only mode..."
                )
                if not render_missing_chapter_gaps(args.novel or "Novel", missing_spans, args.chapters_per_zip):
                    print("[✗] Failed filling missing chapter gaps.")
                    sys.exit(1)

        audio_parts, hf_cover, timeline_files, subtitle_files = download_hf_audio_parts(
            novel_name=args.novel,
            chapter_range=args.chapters,
            repo_id=args.hf_repo,
            token=args.hf_token,
            target_dir=temp_dir,
        )
    elif args.parts:
        audio_parts = [os.path.abspath(p) for p in args.parts if os.path.exists(p)]
    else:
        scan_dir = os.path.abspath(args.dir)
        cands = glob.glob(os.path.join(scan_dir, "*.opus")) + glob.glob(os.path.join(scan_dir, "*.mp3"))
        audio_parts = sorted([c for c in set(cands) if "_master_" not in c.lower()], key=extract_part_number)

    if not audio_parts:
        print("[!] No audio parts found to stitch.")
        sys.exit(1)

    first_base = os.path.splitext(os.path.basename(audio_parts[0]))[0]
    series_title = args.novel or (first_base.split(" - ")[0] if " - " in first_base else "Novel")
    clean_series = re.sub(r'[\/\\:\*\?"<>\|]', "_", series_title).strip()

    all_nums = []
    for ap in audio_parts:
        for lo, hi in re.findall(r"Chapters?\s*(\d+)(?:[-_](\d+))?", ap, re.I):
            all_nums.append(int(lo))
            if hi:
                all_nums.append(int(hi))
    min_ch = min(all_nums) if all_nums else 1
    max_ch = max(all_nums) if all_nums else len(audio_parts)
    range_str = f"{min_ch}-{max_ch}" if min_ch != max_ch else f"{min_ch}"

    target_ext = os.path.splitext(audio_parts[0])[1] or ".opus"
    cov_ext = str(config.get("cover_format", "webp")).lower().lstrip(".") or "webp"
    master_base = f"{clean_series} - Chapters {range_str}_Master"
    master_audio_path = os.path.abspath(args.output or f"{master_base}{target_ext}")
    master_cover_path = os.path.abspath(f"{master_base}_cover.{cov_ext}")
    master_timeline_path = os.path.abspath(f"{master_base}_timeline.json")
    master_subtitles_path = os.path.abspath(f"{master_base}_subtitles.json")

    notify_job_start(series_title, range_str)
    notify_progress(1, "Stitching Master Audio", 40, f"Losslessly merging {len(audio_parts)} audio part(s)...", force=True)

    bitrate = int(config.get("bitrate", 64))
    if not stitch_audio(audio_parts, master_audio_path, bitrate=bitrate, opus_application=config.get("opus_application", "audio")):
        print("[✗] Master audio stitch failed.")
        sys.exit(1)

    total_dur = get_audio_duration(master_audio_path) or 0.0
    timestamps, master_tl, master_subs = merge_master_timelines_and_subtitles(audio_parts, timeline_files, subtitle_files)
    with open(master_timeline_path, "w", encoding="utf-8") as f:
        json.dump(master_tl, f, indent=2, ensure_ascii=False)
    if master_subs:
        with open(master_subtitles_path, "w", encoding="utf-8") as f:
            json.dump(master_subs, f, indent=2, ensure_ascii=False)

    if args.cover and os.path.exists(args.cover):
        master_cover_path = os.path.abspath(args.cover)
    else:
        generate_cover_image(
            series_title=series_title,
            chapter_title=f"Chapters {range_str}",
            chapter_number=range_str,
            author="Author",
            output_jpg_path=master_cover_path,
            cache_dir=".",
            input_dir="novel",
        )
        if not os.path.exists(master_cover_path) and hf_cover and os.path.exists(hf_cover):
            master_cover_path = hf_cover

    notify_progress(2, "Embedding Chapters & Subtitles", 70, f"Duration: {format_timestamp(total_dur)}", force=True)
    prep = prepare_audio_metadata_and_companions(
        audio_path=master_audio_path,
        cover_path=master_cover_path,
        subtitles_path=master_subtitles_path if os.path.exists(master_subtitles_path) else None,
        chapters_timeline=master_tl,
        series_title=series_title,
        chapter_range=range_str,
    )

    upload_target = (args.upload_target or "hf").lower().strip()
    notify_progress(3, f"Uploading Master Audio ({upload_target.upper()})", 88, os.path.basename(master_audio_path), force=True)
    ok_up = dispatch_upload(
        audio_path=master_audio_path,
        title=f"{series_title} - Chapters {range_str} | Complete Audiobook",
        cover_path=master_cover_path,
        subtitles_path=master_subtitles_path if os.path.exists(master_subtitles_path) else None,
        srt_path=prep.get("srt"),
        lrc_path=prep.get("lrc"),
        timeline_path=master_timeline_path,
        timestamps_block="\n".join(timestamps),
        duration_str=format_timestamp(total_dur),
        upload_target=upload_target,
        series_title=series_title,
        chapter_range=range_str,
    )

    if ok_up:
        run_post_upload_sync([series_title], upload_target=upload_target, no_sync=args.no_sync)

    if args.clean_after and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"\n🎉 MASTER AUDIO STITCH COMPLETE! ({format_timestamp(total_dur)})", flush=True)


if __name__ == "__main__":
    main()
