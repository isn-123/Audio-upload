#!/usr/bin/env python3
"""
reconstruct_audiobooks.py
Resumable Existing-Audiobook Reconstruction, Alignment Audit & Hugging Face Upload Pipeline.

Designed for pre-existing multi-chapter MP3 audiobooks (Shadow Slave 019-050,
Lord of the Mysteries 001-033, or any hierarchical novel folder):
1. Discovers chapters (GDrive Chapters/ + ZIP/loose files or --chapters-zip fallback)
   and audio sources (GDrive Audio/|Audios/ subfolders or direct files).
2. Inspects HF <Novel>/db.json to skip already-complete valid releases (never
   overwriting valid existing audio).
3. Scans audio for abnormal dead silence (ffmpeg silencedetect) & stream corruption.
4. Transcribes audio via faster-whisper (with JSON caching so interruptions resume cleanly)
   and aligns spoken audio against a global 4-gram chapter index across ALL chapters.
5. Audits alignments cleanly (identifying dead silence, chapter skips, duplicate replays,
   and confirmed mismatches vs ambiguous sections flagged for manual review).
6. Remuxes/encodes validated audio to Opus, generates accurate _timeline.json +
   _subtitles.{json,srt,lrc}, renders custom-font .webp covers, embeds chapters/art,
   uploads to Hugging Face, and triggers NovelsStream sync if requested.
"""

import argparse
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone

from audio_utils import (
    embed_chapters_into_audio,
    embed_cover_in_audio,
    generate_lrc_from_subtitles,
    generate_srt_from_subtitles,
    get_audio_duration,
)
from audiobook_generator import clean_display_text, sanitize_filename_component, split_into_sentences
from cover_generator import generate_chapter_thumbnail, generate_series_assets_bundle
from extract_novel_chapters import (
    _decode_escaped_unicode,
    discover_remote_novel_contents,
    find_remote_novel,
    fetch_remote_novels,
    get_gdrive_url,
)
from hf_uploader import _update_remote_indexes, fetch_hf_db_records, upload_bundle_to_hf, upload_bundles_batch_to_hf
from novel_info_manager import ensure_novel_assets, ensure_novel_font, get_novel_info


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _norm_tokens(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", " ", (text or "").lower())
    return [t for t in clean.split() if t]


def _extract_part_and_range(filename: str) -> tuple[int, int | None, int | None]:
    clean = _decode_escaped_unicode(os.path.basename(filename))
    m_part = re.match(r"^0*(\d+)\s*[-–]", clean)
    part_num = int(m_part.group(1)) if m_part else 0
    m_rng = re.search(r"Chapters?\s*0*(\d+)\s*[-–]\s*0*(\d+)", clean, re.I)
    if m_rng:
        return part_num, int(m_rng.group(1)), int(m_rng.group(2))
    m_single = re.search(r"Chapter\s*0*(\d+)", clean, re.I)
    if m_single:
        c = int(m_single.group(1))
        return part_num, c, c
    return part_num, None, None


def load_all_novel_chapters(novel_name: str, chapters_zip: str = None, cache_dir: str = None) -> dict[int, dict]:
    """
    Loads all chapter texts for `novel_name` from GDrive Chapters/ and/or explicit --chapters-zip,
    returning {chapter_num: {"number": int, "title": str, "sentences_display": list[str], "tokens": list[str], "opening_tokens": list[str]}}.
    """
    chapters_raw = {}
    remote_novels = fetch_remote_novels(get_gdrive_url())
    _, folder_item = find_remote_novel(novel_name, remote_novels)
    discovered = {"chapters": {}, "audio_items": []}
    if folder_item:
        f_url = folder_item.get("url") or folder_item.get("id")
        discovered = discover_remote_novel_contents(f_url, download_archives=True, include_audio_tree=True)

    # Load from explicit --chapters-zip first if provided (or supplement empty GDrive Chapters/)
    if chapters_zip and os.path.exists(chapters_zip):
        with zipfile.ZipFile(chapters_zip, "r") as zf:
            for inner_name in zf.namelist():
                base = _decode_escaped_unicode(os.path.basename(inner_name))
                if not base or base.startswith(".") or not inner_name.lower().endswith((".txt", ".html", ".htm", ".xhtml")):
                    continue
                m = re.search(r"(?:chapter|episode|ch|ep)[-_ ]*0*(\d+)", base, re.I) or re.match(r"^0*(\d+)\b", base)
                if not m:
                    continue
                ch_num = int(m.group(1))
                raw_txt = zf.read(inner_name).decode("utf-8", errors="replace")
                chapters_raw[ch_num] = (base, raw_txt)

    # Overlay/add GDrive discovered chapters
    for ch_num, item in discovered.get("chapters", {}).items():
        if ch_num in chapters_raw:
            continue
        name = _decode_escaped_unicode(item.get("name", f"Chapter {ch_num}.txt"))
        raw_txt = None
        if item.get("source") == "zip" and item.get("zip_path") and os.path.exists(item["zip_path"]):
            with zipfile.ZipFile(item["zip_path"], "r") as zf:
                raw_txt = zf.read(item["inner_name"]).decode("utf-8", errors="replace")
        elif item.get("download"):
            for attempt in range(4):
                try:
                    req = urllib.request.Request(item["download"], headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=25) as r:
                        raw_txt = r.read().decode("utf-8", errors="replace")
                    break
                except Exception:
                    if attempt < 3:
                        time.sleep(1.5 * (attempt + 1))
        if raw_txt:
            chapters_raw[ch_num] = (name, raw_txt)

    parsed = {}
    for ch_num, (fname, raw_txt) in sorted(chapters_raw.items()):
        lines = [ln.strip() for ln in raw_txt.splitlines() if ln.strip()]
        title_line = f"Chapter {ch_num}"
        if lines and re.match(r"^(?:Chapter|Episode)\s*\d+", lines[0], re.I) and len(lines[0].split()) <= 20:
            title_line = clean_display_text(lines[0])
            # Deduplicate repeated heading on line 2
            if len(lines) > 1 and re.sub(r"[^a-z0-9]", "", lines[1].lower()) == re.sub(r"[^a-z0-9]", "", lines[0].lower()):
                body_lines = lines[2:]
            else:
                body_lines = lines[1:]
        else:
            clean_fn = re.sub(r"\.(?:txt|html?|xhtml)$", "", fname, flags=re.I)
            clean_fn = re.sub(r"^\d+\s*[-_ ]+\s*", "", clean_fn)
            title_line = clean_display_text(clean_fn) or f"Chapter {ch_num}"
            body_lines = lines

        body_clean = clean_display_text("\n".join(body_lines))
        sents = split_into_sentences(body_clean)
        if not sents and body_clean:
            sents = [body_clean]
        full_tokens = _norm_tokens(title_line + " " + body_clean)
        parsed[ch_num] = {
            "number": ch_num,
            "title": title_line,
            "sentences_display": [title_line] + sents,
            "tokens": full_tokens,
            "opening_tokens": full_tokens[:80],
        }
    return parsed, discovered


def build_chapter_ngram_index(chapters: dict[int, dict], n: int = 4) -> dict[tuple[str, ...], set[int]]:
    """Builds a fast inverted n-gram index across all chapters of a novel."""
    inv = defaultdict(set)
    for ch_num, info in chapters.items():
        toks = info.get("tokens") or []
        if len(toks) < n:
            continue
        for i in range(0, len(toks) - n + 1):
            inv[tuple(toks[i : i + n])].add(ch_num)
    # Prune ultra-common boilerplate shingles appearing in too many chapters
    pruned = {k: v for k, v in inv.items() if len(v) <= 18}
    return pruned


def find_chapter_candidates(
    window_tokens: list[str],
    ngram_index: dict[tuple[str, ...], set[int]],
    chapters: dict[int, dict],
    n: int = 4,
    hint_range: tuple[int, int] = None,
    top_k: int = 5,
) -> list[dict]:
    """
    Scores a transcribed window of tokens against ALL chapters in the novel via the
    inverted 4-gram index + token/sequence similarity verification.
    """
    if len(window_tokens) < n:
        return []
    votes = defaultdict(int)
    shingles = [tuple(window_tokens[i : i + n]) for i in range(len(window_tokens) - n + 1)]
    for sh in shingles:
        for ch in ngram_index.get(sh, ()):
            votes[ch] += 1

    # Also boost any explicit spoken "chapter <digits>" mention if valid chapter
    win_str = " ".join(window_tokens)
    for m in re.finditer(r"\bchapter\s+(\d+)\b", win_str):
        cnum = int(m.group(1))
        if cnum in chapters:
            votes[cnum] += 3

    if not votes:
        return []

    ranked_chs = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[: max(top_k * 2, 10)]
    results = []
    win_set = set(window_tokens)
    for ch_num, hit_count in ranked_chs:
        ch_toks = chapters[ch_num]["tokens"]
        if not ch_toks:
            continue
        # Score by best shingle density + opening match + word coverage against window
        overlap_words = len(win_set.intersection(ch_toks)) / max(1, len(win_set))
        shingle_ratio = hit_count / max(1, len(shingles))
        in_hint = bool(hint_range and (hint_range[0] - 1) <= ch_num <= (hint_range[1] + 1))
        score = min(1.0, (0.55 * shingle_ratio) + (0.45 * overlap_words) + (0.08 if in_hint else 0.0))
        results.append({
            "chapter": ch_num,
            "score": round(score, 4),
            "ngram_hits": hit_count,
            "word_overlap": round(overlap_words, 4),
            "in_hint": in_hint,
        })

    results.sort(key=lambda x: (-x["score"], not x["in_hint"], x["chapter"]))
    return results[:top_k]


def parse_silencedetect_output(stderr_text: str) -> list[dict]:
    """Parses ffmpeg silencedetect output into normalized [{start, end, duration}] spans."""
    silences = []
    cur_start = None
    for line in (stderr_text or "").splitlines():
        m_st = re.search(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_st:
            cur_start = float(m_st.group(1))
            continue
        m_en = re.search(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)\s*\|\s*silence_duration:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_en:
            end_val = float(m_en.group(1))
            dur_val = float(m_en.group(2))
            st_val = cur_start if cur_start is not None else max(0.0, end_val - dur_val)
            silences.append({
                "start": round(st_val, 3),
                "end": round(end_val, 3),
                "duration": round(dur_val, 3),
            })
            cur_start = None
    return silences


def detect_audio_silences(audio_path: str, noise_db: float = -40.0, min_duration_sec: float = 4.5) -> list[dict]:
    """Runs ffmpeg silencedetect on an audio file to locate dead-air segments."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-i", audio_path,
        "-af", f"silencedetect=noise={noise_db}dB:d={min_duration_sec}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return parse_silencedetect_output(res.stderr or "")


def _measure_span_volume_db(audio_path: str, start_sec: float, duration_sec: float) -> tuple[float, float]:
    """Returns `(mean_volume_db, max_volume_db)` for `[start_sec, start_sec + duration_sec]`."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-ss", f"{max(0.0, start_sec):.3f}",
        "-t", f"{max(0.1, duration_sec):.3f}",
        "-i", audio_path,
        "-vn", "-af", "volumedetect", "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    stderr = res.stderr or ""
    m_mean = re.search(r"mean_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", stderr)
    m_max = re.search(r"max_volume:\s*(-?[0-9]+(?:\.[0-9]+)?)\s*dB", stderr)
    mean_db = float(m_mean.group(1)) if m_mean else 0.0
    max_db = float(m_max.group(1)) if m_max else 0.0
    return mean_db, max_db


def detect_whisper_silence_gaps(
    audio_path: str,
    whisper_segments: list[dict],
    total_duration: float,
    min_gap_sec: float = 6.0,
) -> tuple[list[dict], list[dict]]:
    """
    Finds gaps between Whisper VAD speech segments (`>= min_gap_sec`) and verifies
    their acoustic loudness via `ffmpeg volumedetect` so low-level room tone/ambient
    noise silences missed by fixed `-52dB` thresholds are caught without harming music.
    Returns `(confirmed_dead_silences, non_speech_audio_gaps)`.
    """
    if not whisper_segments or total_duration <= 0:
        return [], []

    candidate_gaps = []
    first_st = float(whisper_segments[0]["start"])
    if first_st >= min_gap_sec:
        candidate_gaps.append((0.0, first_st))
    prev_end = float(whisper_segments[0]["end"])
    for seg in whisper_segments[1:]:
        cur_st = float(seg["start"])
        if cur_st - prev_end >= min_gap_sec:
            candidate_gaps.append((prev_end, cur_st))
        prev_end = max(prev_end, float(seg["end"]))
    if total_duration - prev_end >= min_gap_sec:
        candidate_gaps.append((prev_end, total_duration))

    dead_silences = []
    non_speech_gaps = []
    for st, en in candidate_gaps:
        dur = en - st
        mean_db, max_db = _measure_span_volume_db(audio_path, st, dur)
        if mean_db <= -36.0 or max_db <= -28.0:
            dead_silences.append({
                "start": round(st, 3),
                "end": round(en, 3),
                "duration": round(dur, 3),
                "mean_db": mean_db,
                "max_db": max_db,
            })
        elif dur >= 20.0:
            non_speech_gaps.append({
                "start": round(st, 3),
                "end": round(en, 3),
                "duration": round(dur, 3),
                "mean_db": mean_db,
                "max_db": max_db,
            })
    return dead_silences, non_speech_gaps


def _refine_chapter_boundary_sec(
    cur_run: dict,
    next_run: dict,
    whisper_segments: list[dict],
    chapters: dict[int, dict],
) -> float:
    """
    Snaps a multi-chapter split point cleanly to the exact Whisper silence pause
    right before Chapter `next_run['chapter']` begins, avoiding mid-sentence cuts.
    """
    mid = round((cur_run["end"] + next_run["start"]) / 2.0, 3)
    lo_bound = max(cur_run["start"] + 5.0, mid - 18.0)
    hi_bound = min(next_run["end"] - 5.0, mid + 18.0)
    if not whisper_segments or hi_bound <= lo_bound:
        return max(cur_run["start"] + 1.0, mid)

    cur_ch = int(cur_run["chapter"])
    next_ch = int(next_run["chapter"])
    near = [s for s in whisper_segments if float(s["end"]) >= lo_bound and float(s["start"]) <= hi_bound]
    if len(near) < 2:
        return max(cur_run["start"] + 1.0, mid)

    ch_pat = re.compile(rf"\bchapter\s+{next_ch}\b", re.I)
    for idx_s in range(1, len(near)):
        if ch_pat.search(str(near[idx_s].get("text", ""))):
            gap_mid = round((float(near[idx_s - 1]["end"]) + float(near[idx_s]["start"])) / 2.0, 3)
            if cur_run["start"] + 1.0 < gap_mid < next_run["end"] - 1.0:
                return gap_mid

    cur_toks = set(chapters.get(cur_ch, {}).get("tokens", []))
    next_toks = set(chapters.get(next_ch, {}).get("tokens", []))
    best_split = mid
    best_score = -1e9
    for idx_s in range(len(near) - 1):
        g_st = float(near[idx_s]["end"])
        g_en = float(near[idx_s + 1]["start"])
        gap_mid = round((g_st + g_en) / 2.0, 3)
        if gap_mid <= cur_run["start"] + 1.0 or gap_mid >= next_run["end"] - 1.0:
            continue
        pause_dur = max(0.0, g_en - g_st)
        left_txt = " ".join(s.get("text", "") for s in near[max(0, idx_s - 2) : idx_s + 1])
        right_txt = " ".join(s.get("text", "") for s in near[idx_s + 1 : min(len(near), idx_s + 4)])
        lt = set(_norm_tokens(left_txt))
        rt = set(_norm_tokens(right_txt))
        l_fit = (len(lt.intersection(cur_toks)) - len(lt.intersection(next_toks))) / max(1, len(lt)) if lt else 0.0
        r_fit = (len(rt.intersection(next_toks)) - len(rt.intersection(cur_toks))) / max(1, len(rt)) if rt else 0.0
        dist_pen = abs(gap_mid - mid) * 0.015
        score = (l_fit + r_fit) + min(2.0, pause_dur) * 0.65 - dist_pen
        if score > best_score:
            best_score = score
            best_split = gap_mid
    return max(cur_run["start"] + 1.0, best_split)


def align_and_audit_segments(
    whisper_segments: list[dict],
    chapters: dict[int, dict],
    ngram_index: dict[tuple[str, ...], set[int]],
    silences: list[dict] = None,
    hint_range: tuple[int, int] = None,
    total_duration: float = 0.0,
    silence_trim_threshold_sec: float = 6.0,
    non_speech_gaps: list[dict] = None,
) -> dict:
    """
    Aligns Whisper-transcribed audio segments against ALL novel chapters, detecting:
    - True chapter boundaries & timestamps
    - Confirmed abnormal dead-silence spans (>= silence_trim_threshold_sec)
    - Skipped chapters within nominal ranges
    - Duplicate replayed audio sections (confirmed duplicate -> excluded cleanly)
    - Confirmed mismatched/unaligned dead spans vs uncertain sections flagged for review

    Never arbitrarily deletes real narration whose chapter alignment is ambiguous.
    """
    silences = silences or []
    if not whisper_segments:
        return {
            "chapter_runs": [],
            "excluded_spans": [],
            "skipped_chapters": [],
            "anomalies": [],
            "needs_manual_review": True,
            "review_reasons": ["No speech segments transcribed"],
        }

    # Build overlapping ~35-word windows over whisper_segments
    windows = []
    n_segs = len(whisper_segments)
    i = 0
    while i < n_segs:
        toks = []
        j = i
        while j < n_segs and len(toks) < 38:
            toks.extend(_norm_tokens(whisper_segments[j].get("text", "")))
            j += 1
        if toks:
            cands = find_chapter_candidates(toks, ngram_index, chapters, hint_range=hint_range, top_k=3)
            best = cands[0] if cands else None
            windows.append({
                "seg_start_idx": i,
                "seg_end_idx": max(i, j - 1),
                "start": float(whisper_segments[i]["start"]),
                "end": float(whisper_segments[max(i, j - 1)]["end"]),
                "word_count": len(toks),
                "tokens": toks,
                "best_chapter": best["chapter"] if best else None,
                "best_score": best["score"] if best else 0.0,
                "candidates": cands,
            })
        if j >= n_segs:
            break
        i = max(i + 1, j - 1)

    # Identify contiguous chapter runs from confident windows (score >= 0.34)
    chapter_runs = []
    anomalies = []
    excluded_spans = []
    review_reasons = []

    for ng in (non_speech_gaps or []):
        anomalies.append({
            "type": "non_speech_audio_gap",
            "start": ng["start"],
            "end": ng["end"],
            "duration": ng["duration"],
            "mean_db": ng.get("mean_db"),
            "max_db": ng.get("max_db"),
            "action": "preserved_for_manual_review",
            "confident": False,
        })
        review_reasons.append(
            f"Long non-speech audio gap ({ng['duration']:.1f}s at {ng['start']:.1f}s-{ng['end']:.1f}s, mean={ng.get('mean_db', 0):.1f}dB)"
        )

    # 1. Flag & schedule trimming for abnormal dead silences >= silence_trim_threshold_sec
    merged_silences = []
    for sil in sorted(silences, key=lambda x: float(x["start"])):
        if float(sil["duration"]) < silence_trim_threshold_sec:
            continue
        if merged_silences and float(sil["start"]) <= merged_silences[-1]["end"] + 1.0:
            merged_silences[-1]["end"] = max(merged_silences[-1]["end"], float(sil["end"]))
            merged_silences[-1]["duration"] = round(merged_silences[-1]["end"] - merged_silences[-1]["start"], 3)
        else:
            merged_silences.append({
                "start": float(sil["start"]),
                "end": float(sil["end"]),
                "duration": float(sil["duration"]),
            })

    for sil in merged_silences:
        if sil["duration"] >= silence_trim_threshold_sec:
            # Keep 0.6s on either side (~1.2s natural breath/pause), exclude the inner dead void
            trim_start = round(sil["start"] + 0.6, 3)
            trim_end = round(sil["end"] - 0.6, 3)
            if trim_end > trim_start + 0.5:
                excluded_spans.append({
                    "start": trim_start,
                    "end": trim_end,
                    "reason": "confirmed_dead_silence",
                    "original_silence_sec": sil["duration"],
                })
                anomalies.append({
                    "type": "dead_silence",
                    "start": sil["start"],
                    "end": sil["end"],
                    "duration": sil["duration"],
                    "action": "trimmed_to_1.2s",
                    "confident": True,
                })

    # 2. Group consecutive high-confidence windows into chapter runs & find suspicious unaligned runs
    cur_run = None
    unmatched_streak = []

    def _flush_unmatched():
        nonlocal unmatched_streak
        if not unmatched_streak:
            return
        u_start = unmatched_streak[0]["start"]
        u_end = unmatched_streak[-1]["end"]
        u_dur = u_end - u_start
        u_tokens = []
        for w in unmatched_streak:
            u_tokens.extend(w["tokens"])
        best_global = max((w["best_score"] for w in unmatched_streak), default=0.0)
        unique_ratio = (len(set(u_tokens)) / max(1, len(u_tokens))) if u_tokens else 1.0
        sample_txt = " ".join(u_tokens[:28])
        # Only auto-exclude non-story speech when proven repetitive loop/gibberish (0.0 match + very low lexical diversity).
        # Any plausible narration that merely failed strict 4-gram matching is preserved and flagged for manual review.
        if u_dur >= 35.0 and len(u_tokens) >= 80 and best_global == 0.0 and unique_ratio < 0.22:
            excluded_spans.append({
                "start": round(u_start, 3),
                "end": round(u_end, 3),
                "reason": "confirmed_unmatched_corrupt_audio",
                "word_count": len(u_tokens),
                "unique_ratio": round(unique_ratio, 3),
            })
            anomalies.append({
                "type": "confirmed_mismatch",
                "start": round(u_start, 3),
                "end": round(u_end, 3),
                "duration": round(u_dur, 2),
                "best_score": best_global,
                "sample_text": sample_txt,
                "action": "excluded_confirmed_invalid",
                "confident": True,
            })
        elif u_dur >= 18.0 and len(u_tokens) >= 25:
            anomalies.append({
                "type": "uncertain_alignment",
                "start": round(u_start, 3),
                "end": round(u_end, 3),
                "duration": round(u_dur, 2),
                "best_score": best_global,
                "sample_text": sample_txt,
                "action": "preserved_for_manual_review",
                "confident": False,
            })
            review_reasons.append(f"Uncertain speech alignment at {u_start:.1f}s-{u_end:.1f}s (max_score={best_global:.2f})")
        unmatched_streak = []

    for w in windows:
        if w["best_chapter"] is not None and w["best_score"] >= 0.34:
            _flush_unmatched()
            ch = w["best_chapter"]
            w_shingles = {tuple(w["tokens"][k : k + 4]) for k in range(max(0, len(w["tokens"]) - 3))}
            is_replaying_in_run = False
            if cur_run and cur_run["chapter"] == ch and w["seg_start_idx"] > cur_run["last_seg_end_idx"] and w_shingles:
                rehit_ratio = len(w_shingles.intersection(cur_run["seen_shingles"])) / max(1, len(w_shingles))
                if rehit_ratio >= 0.68:
                    is_replaying_in_run = True

            if cur_run and cur_run["chapter"] == ch and (w["start"] - cur_run["end"]) <= 300.0 and not is_replaying_in_run:
                if w["seg_start_idx"] >= cur_run["last_seg_end_idx"]:
                    cur_run["tokens"].extend(w["tokens"])
                cur_run["end"] = max(cur_run["end"], w["end"])
                cur_run["last_seg_end_idx"] = max(cur_run["last_seg_end_idx"], w["seg_end_idx"])
                cur_run["scores"].append(w["best_score"])
                cur_run["seen_shingles"].update(w_shingles)
            else:
                if cur_run:
                    chapter_runs.append(cur_run)
                cur_run = {
                    "chapter": ch,
                    "start": w["start"],
                    "end": w["end"],
                    "last_seg_end_idx": w["seg_end_idx"],
                    "scores": [w["best_score"]],
                    "tokens": list(w["tokens"]),
                    "seen_shingles": set(w_shingles),
                }
        else:
            unmatched_streak.append(w)

    _flush_unmatched()
    if cur_run:
        chapter_runs.append(cur_run)

    # 3. Filter noisy outlier hits before duplicate/range detection so single stray 1-window matches
    # (e.g. Ch 97 in a 1-23 file) never expand true bounds, while preserving genuine >=45s audio runs.
    filtered_chapter_runs = []
    lo_anchor = (hint_range[0] - 4) if hint_range else None
    hi_anchor = (hint_range[1] + 4) if hint_range else None
    strong_chapters = [
        r["chapter"]
        for r in chapter_runs
        if (r["end"] - r["start"]) >= 45.0 or (sum(r["scores"]) / max(1, len(r["scores"]))) >= 0.50
    ]
    anchor_chs = strong_chapters or [r["chapter"] for r in chapter_runs]
    med_ch = sorted(anchor_chs)[len(anchor_chs) // 2] if anchor_chs else None

    for idx_r, run in enumerate(chapter_runs):
        r_dur = max(0.0, run["end"] - run["start"])
        r_avg = sum(run["scores"]) / max(1, len(run["scores"]))
        ch = run["chapter"]
        out_of_hint = bool(lo_anchor is not None and (ch < lo_anchor or ch > hi_anchor))
        far_from_median = bool(med_ch is not None and abs(ch - med_ch) > max(12, ((hint_range[1] - hint_range[0] + 1) if hint_range else 20)))

        # Short opening recap/overlap (e.g. Ch 23 <40s at start of a 24-73 file) should not shift bounds earlier
        brief_opening_recap = bool(
            idx_r == 0
            and hint_range
            and ch < hint_range[0]
            and ch >= hint_range[0] - 2
            and r_dur < 45.0
            and len(chapter_runs) > 1
        )
        is_stray_outlier = bool(
            (out_of_hint or far_from_median) and (r_dur < 45.0 or (len(run.get("scores", [])) < 2 and r_avg < 0.70))
            or (out_of_hint and r_dur < 35.0)
            or brief_opening_recap
        )
        if is_stray_outlier:
            anomalies.append({
                "type": "ignored_outlier_window_match",
                "chapter": ch,
                "start": round(run["start"], 3),
                "end": round(run["end"], 3),
                "duration": round(r_dur, 2),
                "avg_score": round(r_avg, 3),
                "action": "ignored_outlier_preserved_audio",
                "confident": False,
            })
            continue
        filtered_chapter_runs.append(run)

    if filtered_chapter_runs:
        chapter_runs = filtered_chapter_runs

    # 3b. Suppress short 1-2 window stray spikes sandwiched between adjacent local chapters (e.g. Ch 43 -> Ch 74 blip -> Ch 44)
    if len(chapter_runs) >= 3:
        locally_clean_runs = []
        for idx_r, run in enumerate(chapter_runs):
            r_dur = max(0.0, run["end"] - run["start"])
            r_avg = sum(run["scores"]) / max(1, len(run["scores"]))
            ch = run["chapter"]
            is_local_blip = False
            if 0 < idx_r < len(chapter_runs) - 1 and (
                r_dur < 25.0 or (r_dur < 55.0 and len(run.get("scores", [])) <= 2 and r_avg < 0.72)
            ):
                prev_ch = chapter_runs[idx_r - 1]["chapter"]
                next_ch = chapter_runs[idx_r + 1]["chapter"]
                is_sandwich = (
                    prev_ch == next_ch
                    and ch != prev_ch
                    and (r_dur < 25.0 or (r_dur < 35.0 and r_avg < 0.72))
                )
                if is_sandwich or (abs(next_ch - prev_ch) <= 3 and abs(ch - prev_ch) >= 4 and abs(ch - next_ch) >= 4):
                    is_local_blip = True
            if is_local_blip:
                anomalies.append({
                    "type": "ignored_outlier_window_match",
                    "chapter": ch,
                    "start": round(run["start"], 3),
                    "end": round(run["end"], 3),
                    "duration": round(r_dur, 2),
                    "avg_score": round(r_avg, 3),
                    "action": "ignored_local_flicker_preserved_audio",
                    "confident": False,
                })
                continue
            if (
                locally_clean_runs
                and locally_clean_runs[-1]["chapter"] == ch
                and (run["start"] - locally_clean_runs[-1]["end"]) <= 120.0
            ):
                prev_clean = locally_clean_runs[-1]
                prev_shingles = prev_clean.get("seen_shingles") or set()
                cur_shingles = run.get("seen_shingles") or set()
                ov_local = (
                    len(cur_shingles.intersection(prev_shingles)) / max(1, min(len(cur_shingles), len(prev_shingles)))
                    if prev_shingles and cur_shingles
                    else 0.0
                )
                if ov_local < 0.72:
                    prev_clean["end"] = max(prev_clean["end"], run["end"])
                    prev_clean["tokens"].extend(run.get("tokens") or [])
                    prev_clean["scores"].extend(run.get("scores") or [])
                    prev_clean["seen_shingles"].update(cur_shingles)
                    continue
            locally_clean_runs.append(run)
        if locally_clean_runs:
            chapter_runs = locally_clean_runs

    # 4. Detect duplicate replays across chapter_runs
    seen_runs_by_ch = defaultdict(list)
    final_runs = []
    for run in chapter_runs:
        ch = run["chapter"]
        prev_list = seen_runs_by_ch[ch]
        r_dur = max(0.0, run["end"] - run["start"])
        is_dup = False
        short_repeat = False
        run_shingles = run.get("seen_shingles") or set()
        for prev in prev_list:
            ov = 0.0
            if run_shingles and prev.get("seen_shingles"):
                ov = len(run_shingles.intersection(prev["seen_shingles"])) / max(1, min(len(run_shingles), len(prev["seen_shingles"])))
            sm_ratio = 0.0
            if len(run["tokens"]) >= 35 and len(prev["tokens"]) >= 35:
                sm_ratio = difflib.SequenceMatcher(None, prev["tokens"][:250], run["tokens"][:250]).ratio()

            # Require >= 45s & >= 50 tokens to auto-exclude duplicate replays safely
            if r_dur >= 45.0 and len(run["tokens"]) >= 50 and (ov >= 0.72 or sm_ratio >= 0.76):
                is_dup = True
                break
            elif 15.0 <= r_dur < 45.0 and len(run["tokens"]) >= 25 and (ov >= 0.78 or sm_ratio >= 0.80):
                short_repeat = True
        if is_dup:
            excluded_spans.append({
                "start": round(run["start"], 3),
                "end": round(run["end"], 3),
                "reason": "confirmed_duplicate_section",
                "chapter": ch,
            })
            anomalies.append({
                "type": "duplicate_segment",
                "chapter": ch,
                "start": round(run["start"], 3),
                "end": round(run["end"], 3),
                "action": "excluded_duplicate",
                "confident": True,
            })
        else:
            if short_repeat:
                anomalies.append({
                    "type": "short_possible_repeat",
                    "chapter": ch,
                    "start": round(run["start"], 3),
                    "end": round(run["end"], 3),
                    "duration": round(r_dur, 2),
                    "action": "preserved_short_repeat",
                    "confident": False,
                })
            run["avg_score"] = round(sum(run["scores"]) / max(1, len(run["scores"])), 4)
            seen_runs_by_ch[ch].append(run)
            final_runs.append(run)

    # 4. Detect chapter skips and out-of-order jumps
    present_chs = [r["chapter"] for r in final_runs]
    skipped_chapters = []
    if present_chs:
        check_lo = hint_range[0] if hint_range else min(present_chs)
        check_hi = hint_range[1] if hint_range else max(present_chs)
        present_set = set(present_chs)
        for expected in range(check_lo, check_hi + 1):
            if expected not in present_set:
                skipped_chapters.append(expected)
        if skipped_chapters:
            anomalies.append({
                "type": "chapter_skip",
                "missing_chapters": skipped_chapters,
                "action": "documented_gap_preserved_audio",
                "confident": True,
            })

    for idx in range(1, len(final_runs)):
        cur_r = final_runs[idx]
        prev_r = final_runs[idx - 1]
        cur_dur = max(0.0, cur_r["end"] - cur_r["start"])
        if cur_r["chapter"] < prev_r["chapter"] - 1 or (cur_r["chapter"] < prev_r["chapter"] and cur_dur >= 45.0):
            msg = f"Out-of-order transition Ch {prev_r['chapter']} -> Ch {cur_r['chapter']} at {cur_r['start']:.1f}s"
            review_reasons.append(msg)
            anomalies.append({
                "type": "out_of_order_chapter",
                "from_chapter": prev_r["chapter"],
                "to_chapter": cur_r["chapter"],
                "at_sec": round(cur_r["start"], 2),
                "action": "preserved_for_manual_review",
                "confident": False,
            })

    # Clean up token lists for serialization & build merged chapter timeline entries
    clean_runs = []
    for r in final_runs:
        if clean_runs and clean_runs[-1]["chapter"] == r["chapter"]:
            clean_runs[-1]["end"] = max(clean_runs[-1]["end"], r["end"])
        else:
            clean_runs.append({
                "chapter": r["chapter"],
                "title": chapters[r["chapter"]]["title"] if r["chapter"] in chapters else f"Chapter {r['chapter']}",
                "start": round(r["start"], 3),
                "end": round(r["end"], 3),
                "confidence": r["avg_score"],
            })

    # Expand contiguous chapter boundaries cleanly across audio timeline
    if total_duration > 0 and clean_runs:
        clean_runs[0]["start"] = 0.0
        for idx in range(len(clean_runs) - 1):
            snapped = _refine_chapter_boundary_sec(clean_runs[idx], clean_runs[idx + 1], whisper_segments, chapters)
            clean_runs[idx]["end"] = max(clean_runs[idx]["start"] + 1.0, snapped)
            clean_runs[idx + 1]["start"] = clean_runs[idx]["end"]
        clean_runs[-1]["end"] = round(total_duration, 3)

    excluded_spans.sort(key=lambda s: s["start"])
    return {
        "chapter_runs": clean_runs,
        "excluded_spans": excluded_spans,
        "skipped_chapters": skipped_chapters,
        "anomalies": anomalies,
        "needs_manual_review": bool(review_reasons),
        "review_reasons": review_reasons,
    }


def compute_keep_intervals(total_duration: float, excluded_spans: list[dict]) -> list[tuple[float, float]]:
    """Computes sorted retained `[start, end]` intervals after subtracting excluded spans."""
    if total_duration <= 0:
        return []
    merged_excl = []
    for sp in sorted(excluded_spans or [], key=lambda x: x["start"]):
        st = max(0.0, float(sp["start"]))
        en = min(total_duration, float(sp["end"]))
        if en <= st + 0.05:
            continue
        if merged_excl and st <= merged_excl[-1][1] + 0.05:
            merged_excl[-1][1] = max(merged_excl[-1][1], en)
        else:
            merged_excl.append([st, en])

    keeps = []
    cursor = 0.0
    for st, en in merged_excl:
        if st > cursor + 0.05:
            keeps.append((round(cursor, 3), round(st, 3)))
        cursor = max(cursor, en)
    if total_duration > cursor + 0.05:
        keeps.append((round(cursor, 3), round(total_duration, 3)))
    return keeps


def _remap_time_after_exclusions(t: float, keep_intervals: list[tuple[float, float]], crossfade_sec: float = 0.025) -> float:
    acc = 0.0
    for idx, (st, en) in enumerate(keep_intervals):
        cf_shift = crossfade_sec if idx > 0 else 0.0
        if t <= st:
            return round(max(0.0, acc - cf_shift), 3)
        if t <= en:
            return round(max(0.0, acc - cf_shift + (t - st)), 3)
        acc += (en - st) - cf_shift
    return round(max(0.0, acc), 3)


def transcribe_audio_cached(audio_path: str, cache_json_path: str, model_size: str = "tiny.en", chunk_sec: float = 600.0) -> list[dict]:
    """
    Transcribes audio with faster-whisper (or openai-whisper) and caches segments JSON.
    Streams multi-hour files in memory-bounded 16kHz PCM windows (`chunk_sec`, default 10 min)
    so peak RAM stays under ~450 MB even on 10-hour audiobooks on 7 GB CI runners.
    """
    if os.path.exists(cache_json_path) and os.path.getsize(cache_json_path) > 10:
        try:
            with open(cache_json_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if isinstance(cached, list) and cached:
                return cached
        except Exception:
            pass

    segments_out = []
    try:
        import gc
        import glob as _glob
        from faster_whisper import WhisperModel
        device = "cpu"
        compute_type = "int8"
        try:
            import torch
            if torch.cuda.is_available():
                # Ensure pip-installed NVIDIA cuDNN/cuBLAS shared libraries are discoverable on Kaggle/Linux
                for _sp in sys.path:
                    if os.path.isdir(os.path.join(_sp, "nvidia")):
                        _lib_dirs = _glob.glob(os.path.join(_sp, "nvidia", "*", "lib"))
                        if _lib_dirs:
                            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
                                _lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
                            )
                            break
                device = "cuda"
                compute_type = "float16"
        except Exception:
            pass
        print(f"  [Whisper] Transcribing '{os.path.basename(audio_path)}' with faster-whisper ({model_size}, {device})...", flush=True)
        try:
            model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=os.cpu_count() or 4)
        except Exception as _gpu_init_exc:
            if device == "cuda":
                print(f"  [!] Whisper CUDA init failed ({_gpu_init_exc}); falling back to CPU int8...", flush=True)
                device = "cpu"
                compute_type = "int8"
                model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=os.cpu_count() or 4)
            else:
                raise
        tmp_pcm = cache_json_path + ".16k.s16le"
        transcribed_via_pcm = False

        def _transcribe_array(arr):
            nonlocal model, device, compute_type
            try:
                segs, _ = model.transcribe(
                    arr,
                    beam_size=1,
                    best_of=1,
                    temperature=0.0,
                    language="en",
                    vad_filter=True,
                    condition_on_previous_text=False,
                )
                return list(segs)
            except Exception as _cuda_run_exc:
                if device == "cuda":
                    print(f"  [!] Whisper CUDA runtime failed ({_cuda_run_exc}); switching model to CPU int8...", flush=True)
                    device = "cpu"
                    compute_type = "int8"
                    model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=os.cpu_count() or 4)
                    segs, _ = model.transcribe(
                        arr,
                        beam_size=1,
                        best_of=1,
                        temperature=0.0,
                        language="en",
                        vad_filter=True,
                        condition_on_previous_text=False,
                    )
                    return list(segs)
                raise

        try:
            import numpy as np
            dec_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", audio_path, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", tmp_pcm,
            ]
            dec_res = subprocess.run(dec_cmd, capture_output=True, text=True)
            if dec_res.returncode == 0 and os.path.exists(tmp_pcm) and os.path.getsize(tmp_pcm) > 0:
                total_bytes = os.path.getsize(tmp_pcm)
                chunk_samples = max(16000, int(chunk_sec * 16000))
                chunk_bytes = chunk_samples * 2
                if total_bytes <= chunk_bytes or not hasattr(np, "frombuffer"):
                    pcm_i16 = np.fromfile(tmp_pcm, dtype=np.int16)
                    whisper_arr = pcm_i16.astype(np.float32) / 32768.0
                    del pcm_i16
                    segs = _transcribe_array(whisper_arr)
                    for seg in segs:
                        txt = (seg.text or "").strip()
                        if txt:
                            segments_out.append({
                                "start": round(float(seg.start), 3),
                                "end": round(float(seg.end), 3),
                                "text": txt,
                            })
                    del whisper_arr
                    gc.collect()
                else:
                    offset_samples = 0
                    chunk_idx = 0
                    with open(tmp_pcm, "rb") as pf:
                        while True:
                            raw = pf.read(chunk_bytes)
                            if not raw:
                                break
                            # Align to 2-byte sample boundary
                            usable = len(raw) - (len(raw) % 2)
                            if usable <= 0:
                                break
                            chunk_idx += 1
                            n_samples = usable // 2
                            offset_sec = offset_samples / 16000.0
                            chunk_dur = n_samples / 16000.0
                            pcm_i16 = np.frombuffer(raw[:usable], dtype=np.int16)
                            whisper_arr = pcm_i16.astype(np.float32) / 32768.0
                            del raw, pcm_i16
                            segs = _transcribe_array(whisper_arr)
                            added = 0
                            for seg in segs:
                                txt = (seg.text or "").strip()
                                if txt:
                                    segments_out.append({
                                        "start": round(offset_sec + float(seg.start), 3),
                                        "end": round(offset_sec + float(seg.end), 3),
                                        "text": txt,
                                    })
                                    added += 1
                            del whisper_arr
                            gc.collect()
                            offset_samples += n_samples
                            print(f"    [Whisper] chunk {chunk_idx}: {offset_sec:.0f}s-{offset_sec + chunk_dur:.0f}s (+{added} segs)", flush=True)
                transcribed_via_pcm = True
        except Exception as dec_exc:
            print(f"  [!] ffmpeg 16kHz PCM pre-decode fallback ({dec_exc}); passing source path directly.", flush=True)
            transcribed_via_pcm = False
        finally:
            if os.path.exists(tmp_pcm):
                try:
                    os.remove(tmp_pcm)
                except Exception:
                    pass

        if not transcribed_via_pcm:
            segs, _ = model.transcribe(
                audio_path,
                beam_size=1,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            for seg in segs:
                txt = (seg.text or "").strip()
                if txt:
                    segments_out.append({
                        "start": round(float(seg.start), 3),
                        "end": round(float(seg.end), 3),
                        "text": txt,
                    })
    except ImportError:
        import whisper
        print(f"  [Whisper] Transcribing '{os.path.basename(audio_path)}' with openai-whisper ({model_size})...", flush=True)
        model = whisper.load_model(model_size)
        res = model.transcribe(audio_path, fp16=False, condition_on_previous_text=False)
        for seg in res.get("segments", []):
            txt = (seg.get("text") or "").strip()
            if txt:
                segments_out.append({
                    "start": round(float(seg["start"]), 3),
                    "end": round(float(seg["end"]), 3),
                    "text": txt,
                })

    with open(cache_json_path, "w", encoding="utf-8") as f:
        json.dump(segments_out, f, ensure_ascii=False)
    return segments_out


def build_aligned_subtitles_from_runs(
    chapter_runs: list[dict],
    chapters: dict[int, dict],
    whisper_segments: list[dict],
    keep_intervals: list[tuple[float, float]] = None,
) -> list[dict]:
    """
    Maps each aligned chapter's sentences proportionally over active spoken Whisper
    timestamps inside that chapter run, producing accurate sentence-level subtitles.
    """
    subs = []
    for run in chapter_runs:
        ch_num = run["chapter"]
        ch_data = chapters.get(ch_num)
        raw_st = run["start"]
        raw_en = run["end"]
        st = _remap_time_after_exclusions(raw_st, keep_intervals) if keep_intervals else raw_st
        en = _remap_time_after_exclusions(raw_en, keep_intervals) if keep_intervals else raw_en
        dur = max(0.5, en - st)

        if ch_data and ch_data.get("sentences_display"):
            sents = ch_data["sentences_display"]
            weights = [max(1.0, len(s.split()) + 0.4) for s in sents]
            total_w = sum(weights)
            cursor = st
            for idx, (s_txt, w) in enumerate(zip(sents, weights)):
                s_dur = dur * (w / total_w)
                s_end = en if idx == len(sents) - 1 else min(en, cursor + s_dur)
                subs.append({
                    "text": s_txt,
                    "start": round(cursor, 3),
                    "end": round(s_end, 3),
                    "chapter": ch_num,
                    "chapter_title": run["title"],
                })
                cursor = s_end
        else:
            # Fallback to Whisper text when chapter text unavailable
            for ws in whisper_segments:
                if ws["end"] > raw_st and ws["start"] < raw_en:
                    wst = _remap_time_after_exclusions(max(raw_st, ws["start"]), keep_intervals) if keep_intervals else max(raw_st, ws["start"])
                    wen = _remap_time_after_exclusions(min(raw_en, ws["end"]), keep_intervals) if keep_intervals else min(raw_en, ws["end"])
                    if wen > wst:
                        subs.append({
                            "text": ws["text"],
                            "start": round(wst, 3),
                            "end": round(wen, 3),
                            "chapter": ch_num,
                            "chapter_title": run["title"],
                        })
    return subs


def _intersect_intervals(span_start: float, span_end: float, keep_intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Intersects `[span_start, span_end]` against retained `keep_intervals`."""
    out = []
    for ks, ke in keep_intervals or []:
        a = max(float(span_start), float(ks))
        b = min(float(span_end), float(ke))
        if b > a + 0.1:
            out.append((round(a, 3), round(b, 3)))
    return out


def _build_chapter_stem_and_title(novel_name: str, ch_num: int, ch_title: str) -> tuple[str, str, str]:
    """Formats consistent chapter-by-chapter filename stem and clean titles."""
    raw_t = str(ch_title or f"Chapter {ch_num}").strip()
    clean_sub = re.sub(r"^(?:Chapter|Episode|Ch|Ep)\s*\d+\s*[-_ :]+", "", raw_t, flags=re.I).strip()
    if clean_sub and not re.match(r"^(?:Chapter|Episode|Ch|Ep)\s*\d+$", clean_sub, flags=re.I):
        safe_sub = sanitize_filename_component(clean_sub)[:90].strip(" .-_")
        display_t = f"Chapter {ch_num}: {clean_sub}"
        stem = f"{novel_name} - Chapter {ch_num} - {safe_sub}" if safe_sub else f"{novel_name} - Chapter {ch_num}"
    else:
        display_t = f"Chapter {ch_num}"
        stem = f"{novel_name} - Chapter {ch_num}"
    return stem, (clean_sub or display_t), display_t


def _reencode_keep_intervals_to_opus(
    src_mp3: str,
    keep_intervals: list[tuple[float, float]],
    out_opus: str,
    bitrate: int = 64,
    sample_rate: int = 48000,
) -> bool:
    """
    Re-encodes audio cleanly to Opus in a single pass. If keep_intervals omits confirmed
    invalid spans, splices retained intervals with smooth 25ms crossfade transitions.
    For single-interval slices (e.g. per-chapter splitting), seeks directly for speed.
    """
    if len(keep_intervals) <= 1:
        st = float(keep_intervals[0][0]) if keep_intervals else 0.0
        en = float(keep_intervals[0][1]) if keep_intervals else 0.0
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning"]
        if st > 0.05:
            cmd.extend(["-accurate_seek", "-ss", f"{st:.3f}"])
        cmd.extend(["-i", src_mp3])
        if en > st:
            cmd.extend(["-t", f"{max(0.2, en - st):.3f}"])
        elif en > 0:
            cmd.extend(["-t", f"{en:.3f}"])
        cmd.extend([
            "-map", "0:a", "-ac", "1", "-ar", str(sample_rate),
            "-af", "afade=t=in:st=0:d=0.008",
            "-c:a", "libopus", "-b:a", f"{bitrate}k", "-vbr", "on", "-application", "audio", "-compression_level", "5",
            out_opus,
        ])
        res = subprocess.run(cmd, capture_output=True, text=True)
        return res.returncode == 0 and os.path.exists(out_opus) and os.path.getsize(out_opus) > 1024

    # Multiple valid intervals -> filter_complex atrim + acrossfade
    parts = []
    for idx, (st, en) in enumerate(keep_intervals):
        parts.append(f"[0:a]atrim=start={st:.3f}:end={en:.3f},asetpts=PTS-STARTPTS,aformat=sample_rates={sample_rate}:channel_layouts=mono[s{idx}]")

    cur_lbl = "[s0]"
    for idx in range(1, len(keep_intervals)):
        out_lbl = f"[m{idx}]" if idx < len(keep_intervals) - 1 else "[aout]"
        parts.append(f"{cur_lbl}[s{idx}]acrossfade=d=0.025:c1=tri:c2=tri{out_lbl}")
        cur_lbl = out_lbl

    fc = ";".join(parts)
    fc_script = None
    if len(keep_intervals) > 8:
        fc_script = os.path.join(os.path.dirname(os.path.abspath(out_opus)), f".fc_{os.getpid()}.txt")
        with open(fc_script, "w", encoding="utf-8") as f:
            f.write(fc)
        fc_args = ["-filter_complex_script", fc_script]
    else:
        fc_args = ["-filter_complex", fc]
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", src_mp3,
        *fc_args,
        "-map", cur_lbl,
        "-c:a", "libopus", "-b:a", f"{bitrate}k", "-vbr", "on", "-application", "audio", "-compression_level", "5",
        out_opus,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        if fc_script and os.path.exists(fc_script):
            try:
                os.remove(fc_script)
            except Exception:
                pass
    return res.returncode == 0 and os.path.exists(out_opus) and os.path.getsize(out_opus) > 1024


def _stream_download_with_retry(url: str, dest_path: str, expected_size: int = None, retries: int = 4) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    if os.path.exists(dest_path) and expected_size and os.path.getsize(dest_path) == expected_size:
        return
    delay = 3.0
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(dest_path, "wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            if not expected_size or os.path.getsize(dest_path) == expected_size:
                return
        except Exception as e:
            if attempt == retries:
                raise e
            time.sleep(delay)
            delay *= 2


def _load_cached_part_audits(from_audit) -> dict[int, dict]:
    """
    Loads precomputed `processed_parts` timelines (`chapter_timeline`, `excluded_spans`)
    from an audit JSON file, list of files, or directory so Whisper does not need to
    re-transcribe parts whose alignment was already verified.
    """
    if not from_audit:
        return {}
    paths = [from_audit] if isinstance(from_audit, str) else list(from_audit)
    json_files = []
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for fn in sorted(files):
                    if fn.endswith(".json") and "audit" in fn.lower():
                        json_files.append(os.path.join(root, fn))
        else:
            json_files.append(p)

    cached = {}
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                data = json.load(f)
            for pp in data.get("processed_parts", []):
                pnum = pp.get("part")
                tl = pp.get("chapter_timeline") or []
                if pnum is not None and tl:
                    cached[int(pnum)] = pp
        except Exception as e:
            print(f"[!] Warning reading cached audit '{jf}': {e}", flush=True)
    return cached


def reconstruct_novel(
    novel_name: str,
    repo_id: str = "ausable14/DB",
    chapters_zip: str = None,
    parts_filter: str = None,
    whisper_model: str = "tiny.en",
    audit_only: bool = False,
    upload_hf: bool = True,
    force_existing: bool = False,
    silence_threshold_sec: float = 6.0,
    work_dir: str = None,
    defer_index: bool = False,
    records_out_path: str = None,
    audit_out_path: str = None,
    split_chapters: bool = True,
    from_audit: str = None,
) -> dict:
    """
    End-to-end reconstruction & alignment verification for `novel_name`.
    Skips releases already validly present on Hugging Face unless `force_existing=True`.
    """
    token = os.getenv("HF_TOKEN")
    if upload_hf and not token and not audit_only:
        raise ValueError("HF_TOKEN environment variable is required when --upload is enabled.")

    work_dir = work_dir or os.path.join(tempfile.gettempdir(), f"reconstruct_{re.sub(r'[^a-z0-9]+', '_', novel_name.lower())}")
    os.makedirs(work_dir, exist_ok=True)

    print(f"\n=== Reconstructing & Auditing Audiobook: {novel_name} ===", flush=True)
    chapters, discovered = load_all_novel_chapters(novel_name, chapters_zip=chapters_zip, cache_dir=work_dir)
    audio_items = discovered.get("audio_items", [])
    print(f"[i] Loaded {len(chapters)} chapters; discovered {len(audio_items)} remote audio file(s).", flush=True)

    # Ensure series font, metadata, and artwork cached locally
    info = get_novel_info(novel_name)
    ensure_novel_assets(novel_name, target_dir="./novel")
    ensure_novel_font(novel_name, target_dir="./fonts")

    # Fetch existing HF records so valid existing releases are never overwritten
    existing_records = fetch_hf_db_records(novel_name=novel_name, repo_id=repo_id, token=token)
    existing_audio_names = {
        str(r.get("original_name", "")).lower()
        for r in existing_records
        if str(r.get("original_name", "")).lower().endswith((".opus", ".mp3", ".m4a", ".m4b"))
    }
    covered_ch_set = set()
    single_covered_ch_set = set()
    for r in existing_records:
        orig_r = str(r.get("original_name", "")).lower()
        if orig_r.endswith((".opus", ".mp3")):
            chs = r.get("chapters")
            if isinstance(chs, list) and chs:
                covered_ch_set.update(chs)
                if len(chs) == 1:
                    single_covered_ch_set.update(chs)
            else:
                _, s_c, e_c = _extract_part_and_range(orig_r)
                if s_c is not None and e_c is not None:
                    covered_ch_set.update(range(s_c, e_c + 1))
                    if s_c == e_c:
                        single_covered_ch_set.add(s_c)

    ngram_index = build_chapter_ngram_index(chapters)

    # Filter parts if requested (e.g., "1-10" or "19,20")
    selected_parts = None
    if parts_filter:
        selected_parts = set()
        for tok in parts_filter.split(","):
            tok = tok.strip()
            if "-" in tok:
                a, b = tok.split("-", 1)
                selected_parts.update(range(int(a), int(b) + 1))
            elif tok.isdigit():
                selected_parts.add(int(tok))

    # Sort audio items numerically by leading part number
    sorted_items = sorted(audio_items, key=lambda x: _extract_part_and_range(x["audio_item"].get("name", ""))[0])

    audit_report = {
        "novel": novel_name,
        "generated_at": _utc_iso(),
        "total_text_chapters": len(chapters),
        "total_audio_sources": len(sorted_items),
        "processed_parts": [],
        "skipped_existing_parts": [],
        "manual_review_items": [],
        "anomalies": [],
    }

    # First ensure series cover.webp + poster.webp exist on HF (skip in deferred parallel slices; handled once in merge step)
    if upload_hf and not audit_only and not defer_index:
        generate_series_assets_bundle(
            series_title=novel_name,
            out_dir=os.path.join(work_dir, "series_covers"),
            upload_to_hf_repo=repo_id,
            hf_token=token,
        )

    audit_json_path = audit_out_path or os.path.join(work_dir, f"{re.sub(r'[^a-z0-9]+', '_', novel_name.lower())}_audit.json")

    def _flush_outputs():
        if records_out_path:
            os.makedirs(os.path.dirname(os.path.abspath(records_out_path)) or ".", exist_ok=True)
            with open(records_out_path, "w", encoding="utf-8") as rf:
                json.dump({"novel": novel_name, "records": collected_hf_records}, rf, indent=2, ensure_ascii=False)
        os.makedirs(os.path.dirname(os.path.abspath(audit_json_path)) or ".", exist_ok=True)
        with open(audit_json_path, "w", encoding="utf-8") as af:
            json.dump(audit_report, af, indent=2, ensure_ascii=False)
        generate_markdown_audit_report(audit_report, os.path.splitext(audit_json_path)[0] + ".md")

    collected_hf_records = []
    precomputed_audits = _load_cached_part_audits(from_audit)
    if precomputed_audits:
        print(f"[⚡] Loaded cached alignments for {len(precomputed_audits)} part(s): {sorted(precomputed_audits.keys())}", flush=True)

    for entry in sorted_items:
        a_it = entry["audio_item"]
        raw_name = a_it.get("name", "")
        part_num, nom_start, nom_end = _extract_part_and_range(raw_name)
        if selected_parts is not None and part_num not in selected_parts:
            continue

        # Check if exact range already exists validly on HF
        active_covered = single_covered_ch_set if split_chapters else covered_ch_set
        if not force_existing and nom_start is not None and nom_end is not None:
            expected_range = set(range(nom_start, nom_end + 1))
            if expected_range.issubset(active_covered) and not audit_only:
                print(f"[→] Skipping part {part_num:03d} ({nom_start}-{nom_end}): already covered validly on HF.", flush=True)
                audit_report["skipped_existing_parts"].append({"part": part_num, "range": f"{nom_start}-{nom_end}"})
                continue

        part_dir = os.path.join(work_dir, f"part_{part_num:03d}")
        os.makedirs(part_dir, exist_ok=True)
        local_mp3 = os.path.join(part_dir, raw_name)
        dl_url = a_it.get("download") or f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={a_it.get('id')}"
        print(f"\n[▶] Part {part_num:03d}: downloading '{raw_name}'...", flush=True)
        _stream_download_with_retry(dl_url, local_mp3, expected_size=a_it.get("size"))

        dur = get_audio_duration(local_mp3) or 0.0
        cached_pp = precomputed_audits.get(part_num) if (not audit_only) else None
        if cached_pp and cached_pp.get("chapter_timeline"):
            print(f"  [⚡] Reusing verified audit for Part {part_num:03d} ({len(cached_pp['chapter_timeline'])} chapters) — skipping Whisper!", flush=True)
            w_segs = []
            runs = []
            for tl_item in cached_pp["chapter_timeline"]:
                ch_n = int(tl_item["chapter"])
                runs.append({
                    "chapter": ch_n,
                    "title": chapters[ch_n]["title"] if ch_n in chapters else f"Chapter {ch_n}",
                    "start": float(tl_item["start"]),
                    "end": float(tl_item["end"]),
                    "confidence": tl_item.get("confidence", 0.9),
                })
            non_speech_gaps = list(cached_pp.get("non_speech_gaps") or [])
            audit = {
                "chapter_runs": runs,
                "excluded_spans": list(cached_pp.get("excluded_spans") or []),
                "skipped_chapters": list(cached_pp.get("skipped_chapters") or []),
                "anomalies": [],
                "needs_manual_review": bool(cached_pp.get("needs_manual_review", False)),
                "review_reasons": list(cached_pp.get("review_reasons") or []),
            }
        else:
            silences = detect_audio_silences(local_mp3, noise_db=-40.0, min_duration_sec=4.5)
            whisper_cache = os.path.join(part_dir, f"{os.path.splitext(raw_name)[0]}.whisper.json")
            w_segs = transcribe_audio_cached(local_mp3, whisper_cache, model_size=whisper_model)
            w_silences, non_speech_gaps = detect_whisper_silence_gaps(
                local_mp3,
                w_segs,
                total_duration=dur,
                min_gap_sec=silence_threshold_sec,
            )
            all_silences = list(silences) + list(w_silences)

            hint = (nom_start, nom_end) if (nom_start and nom_end) else None
            audit = align_and_audit_segments(
                whisper_segments=w_segs,
                chapters=chapters,
                ngram_index=ngram_index,
                silences=all_silences,
                hint_range=hint,
                total_duration=dur,
                silence_trim_threshold_sec=silence_threshold_sec,
                non_speech_gaps=non_speech_gaps,
            )

        # Determine true aligned chapter bounds
        runs = audit["chapter_runs"]
        act_start = min((r["chapter"] for r in runs), default=nom_start or 1)
        act_end = max((r["chapter"] for r in runs), default=nom_end or act_start)
        range_label = f"{act_start}-{act_end}" if act_end != act_start else f"{act_start}"

        part_summary = {
            "part": part_num,
            "source_file": raw_name,
            "nominal_range": f"{nom_start}-{nom_end}" if nom_start else "",
            "aligned_range": range_label,
            "source_duration_sec": round(dur, 2),
            "chapters_detected": len(runs),
            "chapter_timeline": [{"chapter": r["chapter"], "start": r["start"], "end": r["end"]} for r in runs],
            "skipped_chapters": audit["skipped_chapters"],
            "excluded_spans": audit["excluded_spans"],
            "non_speech_gaps": non_speech_gaps,
            "needs_manual_review": audit["needs_manual_review"],
            "review_reasons": audit["review_reasons"],
        }
        audit_report["processed_parts"].append(part_summary)
        for anom in audit["anomalies"]:
            audit_report["anomalies"].append({"part": part_num, **anom})
        if audit["needs_manual_review"]:
            audit_report["manual_review_items"].append({
                "part": part_num,
                "source_file": raw_name,
                "reasons": audit["review_reasons"],
            })

        if audit_only:
            try:
                os.remove(local_mp3)
            except Exception:
                pass
            continue

        # Reconstruct clean audio, timelines, subtitles, cover, and upload to HF
        keep_intervals = compute_keep_intervals(dur, audit["excluded_spans"]) if audit["excluded_spans"] else [(0.0, dur)]
        temp_opus_files = []

        def _build_and_embed_bundle(
            *,
            stem: str,
            slice_intervals: list[tuple[float, float]],
            tl_entries: list[dict],
            subs_data: list[dict],
            cover_title: str,
            cover_num: str,
            track_title: str,
            comp_title: str,
            chapter_range: str,
            err_label: str,
        ) -> dict:
            out_opus = os.path.join(part_dir, f"{stem}.opus")
            out_cover = os.path.join(part_dir, f"{stem}_cover.webp")
            out_tl = os.path.join(part_dir, f"{stem}_timeline.json")
            out_sub_json = os.path.join(part_dir, f"{stem}_subtitles.json")
            out_srt = os.path.join(part_dir, f"{stem}_subtitles.srt")
            out_lrc = os.path.join(part_dir, f"{stem}_subtitles.lrc")

            if not _reencode_keep_intervals_to_opus(local_mp3, slice_intervals, out_opus, bitrate=64):
                raise RuntimeError(f"Opus encoding failed for {err_label}")
            temp_opus_files.append(out_opus)

            with open(out_tl, "w", encoding="utf-8") as f:
                json.dump(tl_entries, f, indent=2, ensure_ascii=False)
            with open(out_sub_json, "w", encoding="utf-8") as f:
                json.dump(subs_data, f, indent=2, ensure_ascii=False)
            generate_srt_from_subtitles(subs_data, out_srt)
            lrc_txt = generate_lrc_from_subtitles(subs_data, out_lrc)

            generate_chapter_thumbnail(
                series_title=novel_name,
                chapter_title=cover_title,
                chapter_number=cover_num,
                author=info.get("author", ""),
                output_path=out_cover,
                cache_dir=part_dir,
                input_dir="novel",
            )
            embed_chapters_into_audio(out_opus, tl_entries, series_title=novel_name, compilation_title=comp_title, author=info.get("author", ""))
            embed_cover_in_audio(
                audio_path=out_opus,
                cover_path=out_cover,
                title=track_title,
                artist=info.get("author", ""),
                album=novel_name,
                track=cover_num,
                lyrics_lrc=lrc_txt[:65000] if lrc_txt else "",
            )
            return {
                "audio_path": out_opus,
                "cover_path": out_cover,
                "subtitles_path": out_sub_json,
                "timeline_path": out_tl,
                "srt_path": out_srt,
                "lrc_path": out_lrc,
                "chapter_range": chapter_range,
                "series_title": novel_name,
            }

        part_bundles = []
        if split_chapters:
            for r in runs:
                ch_num = int(r["chapter"])
                if not force_existing and ch_num in single_covered_ch_set:
                    print(f"  [→] Chapter {ch_num} already stored individually on HF; skipping.", flush=True)
                    continue
                ch_keep = _intersect_intervals(r["start"], r["end"], keep_intervals)
                if not ch_keep:
                    continue
                stem, clean_sub, display_t = _build_chapter_stem_and_title(novel_name, ch_num, r.get("title"))
                est_dur = max(0.5, sum(b - a for a, b in ch_keep) - 0.025 * max(0, len(ch_keep) - 1))
                ch_timeline = [{"number": ch_num, "title": clean_sub, "display_name": display_t, "start": 0.0, "end": round(est_dur, 3)}]
                ch_subs = build_aligned_subtitles_from_runs([r], chapters, w_segs, ch_keep)
                part_bundles.append(
                    _build_and_embed_bundle(
                        stem=stem,
                        slice_intervals=ch_keep,
                        tl_entries=ch_timeline,
                        subs_data=ch_subs,
                        cover_title=display_t,
                        cover_num=str(ch_num),
                        track_title=f"{novel_name} - {display_t}",
                        comp_title=display_t,
                        chapter_range=str(ch_num),
                        err_label=f"{raw_name} Chapter {ch_num}",
                    )
                )
            part_summary["chapters_split"] = True
            part_summary["chapter_files_generated"] = len(part_bundles)
        else:
            clean_runs = []
            for r in runs:
                new_st = _remap_time_after_exclusions(r["start"], keep_intervals) if audit["excluded_spans"] else r["start"]
                new_en = _remap_time_after_exclusions(r["end"], keep_intervals) if audit["excluded_spans"] else r["end"]
                if new_en > new_st + 0.5:
                    clean_runs.append({
                        "number": r["chapter"],
                        "title": r["title"],
                        "display_name": r["title"],
                        "start": round(new_st, 3),
                        "end": round(new_en, 3),
                    })
            stem = f"{novel_name} - Chapters {range_label}" if "-" in range_label else f"{novel_name} - Chapter {range_label}"
            subs_data = build_aligned_subtitles_from_runs(runs, chapters, w_segs, keep_intervals if audit["excluded_spans"] else None)
            part_bundles.append(
                _build_and_embed_bundle(
                    stem=stem,
                    slice_intervals=keep_intervals,
                    tl_entries=clean_runs,
                    subs_data=subs_data,
                    cover_title=f"Chapters {range_label}",
                    cover_num=range_label,
                    track_title=f"{novel_name} - Chapters {range_label}",
                    comp_title=f"Chapters {range_label}",
                    chapter_range=range_label,
                    err_label=raw_name,
                )
            )
            part_summary["chapters_split"] = False

        if upload_hf and part_bundles:
            if len(part_bundles) == 1:
                b0 = part_bundles[0]
                res_map = upload_bundle_to_hf(
                    audio_path=b0["audio_path"],
                    cover_path=b0["cover_path"],
                    subtitles_path=b0["subtitles_path"],
                    timeline_path=b0["timeline_path"],
                    srt_path=b0["srt_path"],
                    lrc_path=b0["lrc_path"],
                    repo_id=repo_id,
                    token=token,
                    path_in_repo=novel_name,
                    series_title=novel_name,
                    chapter_range=b0["chapter_range"],
                    package_as_zip=False,
                    defer_index=defer_index,
                )
                collected_hf_records.extend(res_map.get("all", []))
            else:
                recs = upload_bundles_batch_to_hf(
                    bundles=part_bundles,
                    repo_id=repo_id,
                    token=token,
                    path_in_repo=novel_name,
                    series_title=novel_name,
                    defer_index=defer_index,
                )
                collected_hf_records.extend(recs)

        # Clean large MP3/Opus files between parts to save disk space and checkpoint immediately
        for fp in (local_mp3, *temp_opus_files):
            try:
                if os.path.exists(fp):
                    os.remove(fp)
            except Exception:
                pass
        _flush_outputs()

    _flush_outputs()
    return audit_report


def generate_markdown_audit_report(audit_report: dict, out_md_path: str) -> str:
    """Writes a human-readable Markdown alignment & anomaly audit summary."""
    lines = [
        f"# Alignment Audit Report: {audit_report.get('novel', '')}",
        "",
        f"- **Generated:** {audit_report.get('generated_at', '')}",
        f"- **Total Text Chapters:** {audit_report.get('total_text_chapters', 0)}",
        f"- **Total Audio Sources:** {audit_report.get('total_audio_sources', 0)}",
        f"- **Processed Parts:** {len(audit_report.get('processed_parts', []))}",
        f"- **Skipped Existing Parts:** {len(audit_report.get('skipped_existing_parts', []))}",
        f"- **Manual Review Flags:** {len(audit_report.get('manual_review_items', []))}",
        "",
        "## Anomalies Detected",
    ]
    anoms = audit_report.get("anomalies", [])
    if not anoms:
        lines.append("- None detected.")
    else:
        for a in anoms:
            lines.append(f"- `{a}`")
    lines.append("")
    lines.append("## Processed Parts")
    for p in audit_report.get("processed_parts", []):
        lines.append(
            f"- Part {p.get('part'):03d} (`{p.get('source_file')}`): nominal `{p.get('nominal_range')}` -> aligned `{p.get('aligned_range')}`, "
            f"chapters={p.get('chapters_detected')}, skipped={p.get('skipped_chapters')}, excluded={len(p.get('excluded_spans', []))}, review={p.get('needs_manual_review')}"
        )
    text = "\n".join(lines) + "\n"
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(text)
    return out_md_path


def merge_collected_records(records_dir: str, repo_id: str = "ausable14/DB", target_novel: str = None) -> dict:
    """
    Atomically merges all `records_*.json` files emitted by parallel matrix slices into
    Hugging Face `<Novel>/db.json` + `manifest.json`, and uploads series cover/poster assets.
    """
    from huggingface_hub import HfApi
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required to merge HF indexes.")
    api = HfApi(token=token)

    by_novel = defaultdict(list)
    for root, _, files in os.walk(records_dir):
        for fn in sorted(files):
            if fn.startswith("records_") and fn.endswith(".json"):
                with open(os.path.join(root, fn), "r", encoding="utf-8") as f:
                    obj = json.load(f)
                n_name = obj.get("novel")
                recs = obj.get("records", [])
                if n_name and recs:
                    by_novel[n_name].extend(recs)

    novels_to_finalize = list(by_novel.keys())
    if target_novel and target_novel.lower() != "both":
        if target_novel not in novels_to_finalize:
            novels_to_finalize.append(target_novel)
    elif target_novel and target_novel.lower() == "both":
        for n in ("Shadow Slave", "Lord of the Mysteries"):
            if n not in novels_to_finalize:
                novels_to_finalize.append(n)

    summary = {}
    for n_name in novels_to_finalize:
        recs = by_novel.get(n_name, [])
        if recs:
            _update_remote_indexes(api, repo_id, "dataset", token, n_name, recs)
        # Ensure series cover & poster exist in HF index without overwriting valid live .dat IDs
        existing = fetch_hf_db_records(novel_name=n_name, repo_id=repo_id, token=token)
        existing_roles = {r.get("role") for r in existing if isinstance(r, dict)}
        if not {"series_cover", "series_poster"}.issubset(existing_roles):
            generate_series_assets_bundle(
                series_title=n_name,
                out_dir=os.path.join(tempfile.gettempdir(), "final_series_covers"),
                upload_to_hf_repo=repo_id,
                hf_token=token,
            )
        summary[n_name] = len(recs)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct, align, audit, and upload existing audiobooks.")
    parser.add_argument("--novel", default="both", help="Novel name (e.g. 'Shadow Slave', 'Lord of the Mysteries', 'both')")
    parser.add_argument("--repo", default=os.getenv("HF_REPO", "ausable14/DB"))
    parser.add_argument("--chapters-zip", help="Optional local path or URL to chapter text ZIP")
    parser.add_argument("--parts", help="Optional comma/range filter of part numbers (e.g. '1-10' or '19,20')")
    parser.add_argument("--whisper-model", default="tiny.en")
    parser.add_argument("--silence-threshold", type=float, default=6.0)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--no-upload", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--defer-index", action="store_true")
    parser.add_argument("--records-out", help="Output path for deferred HF record list JSON")
    parser.add_argument("--audit-out", help="Output path for alignment audit JSON")
    parser.add_argument("--work-dir", help="Optional scratch directory for downloaded audio and caches")
    parser.add_argument("--merge-records-dir", help="Merge all deferred records_*.json inside directory to HF")
    parser.add_argument("--split-chapters", action="store_true", dest="split_chapters", default=True, help="Split aligned audiobooks into individual chapter-by-chapter releases (default)")
    parser.add_argument("--merged", action="store_false", dest="split_chapters", help="Upload a single multi-chapter compilation per part instead of splitting per chapter")
    parser.add_argument("--from-audit", action="append", help="Precomputed audit JSON file(s) or directory to reuse chapter_timeline & excluded_spans without re-running Whisper")
    args = parser.parse_args()

    if args.merge_records_dir:
        res = merge_collected_records(args.merge_records_dir, repo_id=args.repo, target_novel=args.novel)
        print(json.dumps(res, indent=2))
        sys.exit(0)

    ch_zip = args.chapters_zip
    if ch_zip and ch_zip.startswith("http"):
        dl_zip = os.path.join(tempfile.gettempdir(), "chapters_source.zip")
        hdrs = {"User-Agent": "Mozilla/5.0"}
        gh_pat = (os.getenv("GH_PAT") or os.getenv("GITHUB_TOKEN") or "").strip()
        if gh_pat and ("github.com" in ch_zip or "api.github.com" in ch_zip):
            hdrs["Authorization"] = f"token {gh_pat}"
            hdrs["Accept"] = "application/octet-stream"

        class _StripAuthRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
                if new_req and "github.com" not in urllib.parse.urlsplit(newurl).netloc:
                    new_req.remove_header("Authorization")
                    new_req.remove_header("Accept")
                return new_req

        opener = urllib.request.build_opener(_StripAuthRedirect())
        req = urllib.request.Request(ch_zip, headers=hdrs)
        with opener.open(req, timeout=120) as r, open(dl_zip, "wb") as f:
            shutil.copyfileobj(r, f)
        ch_zip = dl_zip

    report = reconstruct_novel(
        novel_name=args.novel,
        repo_id=args.repo,
        chapters_zip=ch_zip,
        parts_filter=args.parts,
        whisper_model=args.whisper_model,
        audit_only=args.audit_only,
        upload_hf=not args.no_upload,
        force_existing=args.force,
        silence_threshold_sec=args.silence_threshold,
        work_dir=args.work_dir,
        defer_index=args.defer_index,
        records_out_path=args.records_out,
        audit_out_path=args.audit_out,
        split_chapters=args.split_chapters,
        from_audit=args.from_audit,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
