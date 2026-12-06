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
    load_config,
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
        body_paragraphs = "\n\n".join(clean_display_text(ln) for ln in body_lines if clean_display_text(ln)) or body_clean
        sents = split_into_sentences(body_clean)
        if not sents and body_clean:
            sents = [body_clean]
        full_tokens = _norm_tokens(title_line + " " + body_clean)
        parsed[ch_num] = {
            "number": ch_num,
            "title": title_line,
            "body_text": body_paragraphs,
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
    return (True if os.path.exists(out_opus) and os.path.getsize(out_opus) > 1024 else False) if res.returncode == 0 else False


def _expected_chapter_duration_sec(ch_data: dict | None) -> float:
    toks = (ch_data or {}).get("tokens") or []
    if len(toks) >= 20:
        return max(60.0, len(toks) / 2.45)
    return 600.0


def _estimate_record_duration_sec(rec: dict | None) -> float:
    if not isinstance(rec, dict):
        return 0.0
    if rec.get("duration_sec"):
        try:
            return float(rec["duration_sec"])
        except Exception:
            pass
    sz = rec.get("size_mb")
    if sz is not None:
        try:
            return max(10.0, (float(sz) - 0.14) * 122.0)
        except Exception:
            pass
    return 0.0


def _should_stitch_boundary_pair(dur_a: float, dur_b: float, exp_dur: float) -> bool:
    if min(dur_a, dur_b) < 20.0:
        return False
    exp = max(60.0, float(exp_dur or 600.0))
    return min(dur_a, dur_b) < 0.78 * exp and max(dur_a, dur_b) < 0.92 * exp and (dur_a + dur_b) <= 1.38 * exp


def _concat_opus_fragments(
    head_opus: str,
    tail_opus: str,
    out_opus: str,
    bitrate: int = 64,
    sample_rate: int = 48000,
) -> bool:
    os.makedirs(os.path.dirname(os.path.abspath(out_opus)) or ".", exist_ok=True)
    fc = (
        f"[0:a]aformat=sample_rates={sample_rate}:channel_layouts=mono[a0];"
        f"[1:a]aformat=sample_rates={sample_rate}:channel_layouts=mono[a1];"
        f"[a0][a1]acrossfade=d=0.025:c1=tri:c2=tri[aout]"
    )
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", head_opus, "-i", tail_opus,
        "-filter_complex", fc,
        "-map", "[aout]",
        "-c:a", "libopus", "-b:a", f"{bitrate}k", "-vbr", "on", "-application", "audio", "-compression_level", "5",
        out_opus,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and os.path.exists(out_opus) and os.path.getsize(out_opus) > 1024


def _download_hf_asset(
    remote_path_or_url: str,
    dest_path: str,
    repo_id: str = "ausable14/DB",
    token: str = None,
) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)
    target = str(remote_path_or_url or "").strip()
    byte_offset = None
    byte_length = None
    m_slice = re.search(r"#offset=(\d+)&length=(\d+)$", target)
    if m_slice:
        byte_offset = int(m_slice.group(1))
        byte_length = int(m_slice.group(2))
        target = target[: m_slice.start()]

    if target.startswith("http") or byte_offset is not None:
        if target.startswith("http"):
            req_url = urllib.parse.quote(target, safe=":/?&=%")
        else:
            req_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(target, safe='/')}"
        headers = {"User-Agent": "Mozilla/5.0"}
        if token and "huggingface.co" in req_url:
            headers["Authorization"] = f"Bearer {token}"
        if byte_offset is not None and byte_length is not None and byte_length > 0:
            headers["Range"] = f"bytes={byte_offset}-{byte_offset + byte_length - 1}"
        req = urllib.request.Request(req_url, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)
        return dest_path

    from huggingface_hub import hf_hub_download
    local_dl = hf_hub_download(repo_id=repo_id, filename=target, repo_type="dataset", token=token)
    shutil.copy2(local_dl, dest_path)
    return dest_path


def _build_complete_chapter_bundle(
    *,
    novel_name: str,
    author: str,
    ch_num: int,
    ch_title: str,
    ch_data: dict | None,
    out_dir: str,
    opus_path: str = None,
    src_mp3: str = None,
    slice_intervals: list[tuple[float, float]] = None,
    whisper_segments: list[dict] = None,
    raw_run: dict = None,
    source_part: int = None,
    is_stitched: bool = False,
    bitrate: int = 64,
    err_label: str = "",
) -> dict:
    """Builds or wraps an Opus file into a complete chapter bundle with timeline, subs, cover, and tags."""
    stem, clean_sub, display_t = _build_chapter_stem_and_title(novel_name, ch_num, ch_title)
    os.makedirs(out_dir, exist_ok=True)
    out_opus = os.path.join(out_dir, f"{stem}.opus")
    out_cover = os.path.join(out_dir, f"{stem}_cover.webp")
    out_tl = os.path.join(out_dir, f"{stem}_timeline.json")
    out_sub_json = os.path.join(out_dir, f"{stem}_subtitles.json")
    out_srt = os.path.join(out_dir, f"{stem}_subtitles.srt")
    out_lrc = os.path.join(out_dir, f"{stem}_subtitles.lrc")

    if opus_path:
        if os.path.abspath(opus_path) != os.path.abspath(out_opus):
            shutil.copy2(opus_path, out_opus)
        est_dur = get_audio_duration(out_opus) or 0.5
        subs_run = {"chapter": ch_num, "title": display_t, "start": 0.0, "end": est_dur}
        subs_keep = None
        subs_whisper = []
    else:
        keeps = slice_intervals or []
        if not _reencode_keep_intervals_to_opus(src_mp3, keeps, out_opus, bitrate=bitrate):
            raise RuntimeError(f"Opus encoding failed for {err_label or stem}")
        est_dur = max(0.5, sum(b - a for a, b in keeps) - 0.025 * max(0, len(keeps) - 1)) if keeps else (get_audio_duration(out_opus) or 0.5)
        subs_run = raw_run or {"chapter": ch_num, "title": display_t, "start": 0.0, "end": est_dur}
        subs_keep = keeps
        subs_whisper = whisper_segments or []

    tl_entries = [{"number": ch_num, "title": clean_sub, "display_name": display_t, "start": 0.0, "end": round(est_dur, 3)}]
    ch_map_sub = {ch_num: ch_data} if ch_data else {}
    subs_data = build_aligned_subtitles_from_runs([subs_run], ch_map_sub, subs_whisper, subs_keep)

    with open(out_tl, "w", encoding="utf-8") as f:
        json.dump(tl_entries, f, indent=2, ensure_ascii=False)
    with open(out_sub_json, "w", encoding="utf-8") as f:
        json.dump(subs_data, f, indent=2, ensure_ascii=False)
    generate_srt_from_subtitles(subs_data, out_srt)
    lrc_txt = generate_lrc_from_subtitles(subs_data, out_lrc)

    generate_chapter_thumbnail(
        series_title=novel_name,
        chapter_title=display_t,
        chapter_number=str(ch_num),
        author=author,
        output_path=out_cover,
        cache_dir=out_dir,
        input_dir="novel",
    )
    embed_chapters_into_audio(out_opus, tl_entries, series_title=novel_name, compilation_title=display_t, author=author)
    embed_cover_in_audio(
        audio_path=out_opus,
        cover_path=out_cover,
        title=f"{novel_name} - {display_t}",
        artist=author,
        album=novel_name,
        track=str(ch_num),
        lyrics_lrc=lrc_txt[:65000] if lrc_txt else "",
    )
    extra_meta = {"duration_sec": round(est_dur, 2)}
    if source_part is not None:
        extra_meta["source_part"] = int(source_part)
    if is_stitched:
        extra_meta["stitched"] = True
    return {
        "audio_path": out_opus,
        "cover_path": out_cover,
        "subtitles_path": out_sub_json,
        "timeline_path": out_tl,
        "srt_path": out_srt,
        "lrc_path": out_lrc,
        "chapter_range": str(ch_num),
        "series_title": novel_name,
        "extra_meta": extra_meta,
    }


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


def _parse_int_range_filter(spec: str = None) -> set[int] | None:
    if not spec:
        return None
    vals = set()
    for tok in str(spec).split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            vals.update(range(int(a), int(b) + 1))
        elif tok.isdigit():
            vals.add(int(tok))
    return vals or None


def _resolve_cached_part_audit(cached_pp: dict, chapters: dict, dur: float) -> tuple[list[dict], list[dict]]:
    """Resolves `end: null` sentinel bounds in cached timeline/exclusions against actual `dur`."""
    total_dur = max(0.0, float(dur or 0.0))
    runs = []
    for tl_item in cached_pp.get("chapter_timeline") or []:
        ch_n = int(tl_item["chapter"])
        st = max(0.0, float(tl_item["start"]))
        raw_end = tl_item.get("end")
        en = total_dur if raw_end is None else float(raw_end)
        if total_dur > 0:
            st = min(st, total_dur)
            en = min(en, total_dur)
        if en <= st + 0.05:
            continue
        runs.append({
            "chapter": ch_n,
            "title": chapters[ch_n]["title"] if ch_n in chapters else f"Chapter {ch_n}",
            "start": round(st, 3),
            "end": round(en, 3),
            "confidence": tl_item.get("confidence", 0.9),
        })

    excl_spans = []
    for sp in cached_pp.get("excluded_spans") or []:
        st = max(0.0, float(sp["start"]))
        raw_end = sp.get("end")
        en = total_dur if raw_end is None else float(raw_end)
        if total_dur > 0:
            st = min(st, total_dur)
            en = min(en, total_dur)
        if en <= st + 0.05:
            continue
        sp_copy = dict(sp)
        sp_copy["start"] = round(st, 3)
        sp_copy["end"] = round(en, 3)
        excl_spans.append(sp_copy)
    return runs, excl_spans


def _synthesize_missing_chapter_bundle(
    *,
    novel_name: str,
    ch_num: int,
    ch_data: dict,
    out_dir: str,
) -> dict | None:
    """Generates an audio bundle for a chapter missing from cached/source MP3s using Fish Audio TTS."""
    if not ch_data:
        return None
    api_key = (os.getenv("FISH_AUDIO_API_KEY") or "").strip()
    if not api_key:
        try:
            api_key = (load_config().get("api_key") or "").strip()
        except Exception:
            api_key = ""
    if not api_key:
        return None

    os.makedirs(out_dir, exist_ok=True)
    title_raw = clean_display_text(ch_data.get("title") or f"Chapter {ch_num}")
    m_sub = re.match(r"^(?:Chapter|Episode)\s*\d+\s*[-–:]+\s*(.+)$", title_raw, re.I)
    clean_sub = m_sub.group(1).strip() if m_sub else ""
    header_line = f"Chapter - {ch_num} - {clean_sub}" if clean_sub else f"Chapter - {ch_num}"
    body_txt = (ch_data.get("body_text") or "").strip()
    if not body_txt:
        sents = [s for s in (ch_data.get("sentences_display") or []) if s]
        body_txt = "\n\n".join(sents[1:] if len(sents) > 1 else sents)
    if not body_txt:
        return None

    safe_sub = sanitize_filename_component(clean_sub) if clean_sub else ""
    fname = f"{sanitize_filename_component(novel_name)} - Chapter {ch_num}" + (f" - {safe_sub}" if safe_sub else "") + ".txt"
    txt_path = os.path.abspath(os.path.join(out_dir, fname))
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"{header_line}\n\n{body_txt}\n")

    from generate_and_upload import process_single_chapter

    cfg = load_config()
    prev_series = os.environ.get("SERIES_TITLE")
    os.environ["SERIES_TITLE"] = novel_name
    try:
        res = process_single_chapter(
            txt_path,
            threads=int(cfg.get("threads", 16) or 16),
            speed=float(cfg.get("speed", 1.0) or 1.0),
            upload_target="hf",
            defer_upload=True,
        )
    finally:
        if prev_series is None:
            os.environ.pop("SERIES_TITLE", None)
        else:
            os.environ["SERIES_TITLE"] = prev_series
    return res if isinstance(res, dict) else None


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
    chapters_filter: str = None,
    max_chapters: int = None,
    require_cached_audit: bool = False,
    chapters_per_zip: int = None,
    upload_telegram: bool = False,
    missing_chapters_mode: str = "skip",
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
    single_ch_meta: dict[int, dict] = {}
    for r in existing_records:
        orig_r = str(r.get("original_name", "")).lower()
        role_r = str(r.get("role", "")).lower()
        if role_r == "chapter_zip":
            z_chs = r.get("chapters") or []
            if isinstance(z_chs, list) and z_chs:
                covered_ch_set.update(int(c) for c in z_chs)
                single_covered_ch_set.update(int(c) for c in z_chs)
            z_entries = r.get("entries") or []
            for ze in z_entries:
                if not isinstance(ze, dict):
                    continue
                if ze.get("role") in ("chapter_audio", "audio") and ze.get("chapter") is not None:
                    zc = int(ze["chapter"])
                    covered_ch_set.add(zc)
                    single_covered_ch_set.add(zc)
                    meta_copy = {
                        "chapters": [zc],
                        "original_name": ze.get("original_name") or orig_r,
                        "path": f"{r.get('path', '')}#offset={ze.get('offset')}&length={ze.get('length')}" if (ze.get("offset") is not None and ze.get("length")) else r.get("path", ""),
                        "direct_url": r.get("direct_url", ""),
                        "size_mb": round(float(ze.get("length", 0)) / (1024 * 1024), 2) if ze.get("length") else r.get("size_mb", 0),
                    }
                    if ze.get("duration_sec") is not None:
                        meta_copy["duration_sec"] = ze["duration_sec"]
                    if ze.get("source_part") is not None:
                        meta_copy["source_part"] = ze["source_part"]
                    if ze.get("stitched"):
                        meta_copy["stitched"] = True
                    single_ch_meta[zc] = meta_copy
            continue
        if orig_r.endswith((".opus", ".mp3")):
            chs = r.get("chapters")
            if isinstance(chs, list) and chs:
                covered_ch_set.update(chs)
                if len(chs) == 1:
                    c0 = int(chs[0])
                    single_covered_ch_set.add(c0)
                    single_ch_meta[c0] = dict(r)
            else:
                _, s_c, e_c = _extract_part_and_range(orig_r)
                if s_c is not None and e_c is not None:
                    covered_ch_set.update(range(s_c, e_c + 1))
                    if s_c == e_c:
                        single_covered_ch_set.add(s_c)
                        single_ch_meta[s_c] = dict(r)

    cfg = load_config()
    eff_cpz = int(chapters_per_zip) if chapters_per_zip is not None else int(cfg.get("chapters_per_zip", 50) or 0)
    missing_mode = (missing_chapters_mode or "skip").lower().strip()
    if missing_mode not in ("skip", "generate"):
        missing_mode = "skip"

    ngram_index = build_chapter_ngram_index(chapters)

    # Filter parts & chapters if requested (e.g., parts="1-10", chapters="1-100", max_chapters=100)
    selected_parts = _parse_int_range_filter(parts_filter)
    explicit_chapters = _parse_int_range_filter(chapters_filter)

    # Sort audio items numerically by leading part number
    sorted_items = sorted(audio_items, key=lambda x: _extract_part_and_range(x["audio_item"].get("name", ""))[0])

    audit_report = {
        "novel": novel_name,
        "generated_at": _utc_iso(),
        "total_text_chapters": len(chapters),
        "total_audio_sources": len(sorted_items),
        "missing_chapters_mode": missing_mode,
        "processed_parts": [],
        "skipped_existing_parts": [],
        "missed_chapters": [],
        "generated_chapters": [],
        "skipped_missing_chapters": [],
        "manual_review_items": [],
        "anomalies": [],
    }

    # First ensure series cover.webp + poster.webp exist on HF (skip in deferred parallel slices or if already present)
    existing_roles = {r.get("role") for r in existing_records if isinstance(r, dict)}
    if upload_hf and not audit_only and not defer_index and not {"series_cover", "series_poster"}.issubset(existing_roles):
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
    pending_zip_bundles: list[dict] = []
    deferred_boundary_meta: dict[int, dict] = {}
    boundary_cache_dir = os.path.join(work_dir, "boundary_cache")
    flush_state = {"zip_batches": 0}

    def _record_hf_results(new_recs: list[dict]):
        for nrec in new_recs:
            rep_i = next(
                (
                    i
                    for i, r in enumerate(collected_hf_records)
                    if (nrec.get("id") and r.get("id") == nrec["id"])
                    or (nrec.get("original_name") and r.get("original_name") == nrec["original_name"] and r.get("role") == nrec.get("role"))
                ),
                None,
            )
            if rep_i is not None:
                collected_hf_records[rep_i] = nrec
            else:
                collected_hf_records.append(nrec)

    def _cleanup_bundle_files(bundles_list: list[dict]):
        for b in bundles_list:
            for k in ("audio_path", "cover_path", "subtitles_path", "timeline_path", "srt_path", "lrc_path"):
                fp = b.get(k)
                if fp and os.path.exists(fp):
                    try:
                        os.remove(fp)
                    except Exception:
                        pass

    def _flush_bundle_chunk(chunk_bundles: list[dict], *, use_zip: bool):
        if not chunk_bundles:
            return
        try:
            if len(chunk_bundles) == 1:
                b0 = chunk_bundles[0]
                single_kw = dict(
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
                    package_as_zip=use_zip,
                    defer_index=defer_index,
                    extra_meta=b0.get("extra_meta"),
                )
                if use_zip and upload_telegram:
                    single_kw["upload_telegram"] = True
                res_map = upload_bundle_to_hf(**single_kw)
                new_recs = res_map.get("all", [])
                if not use_zip and upload_telegram:
                    try:
                        from telegram_uploader import send_audio_bundle
                        send_audio_bundle(
                            audio_path=b0["audio_path"],
                            cover_path=b0.get("cover_path"),
                            subtitles_path=b0.get("subtitles_path"),
                            srt_path=b0.get("srt_path"),
                            lrc_path=b0.get("lrc_path"),
                            timeline_path=b0.get("timeline_path"),
                            title=f"{novel_name} - Chapter {b0.get('chapter_range')}",
                            series_title=novel_name,
                            chapter_range=str(b0.get("chapter_range") or ""),
                            try_hf_fallback=False,
                        )
                    except Exception as tge:
                        print(f"  [!] Warning delivering single chapter to Telegram: {tge}", flush=True)
            else:
                kwargs = dict(
                    bundles=chunk_bundles,
                    repo_id=repo_id,
                    token=token,
                    path_in_repo=novel_name,
                    series_title=novel_name,
                    defer_index=defer_index,
                )
                if use_zip:
                    kwargs["chapters_per_zip"] = eff_cpz
                    kwargs["upload_telegram"] = upload_telegram
                new_recs = upload_bundles_batch_to_hf(**kwargs)
            if use_zip:
                flush_state["zip_batches"] += 1
            _record_hf_results(new_recs)
        finally:
            if use_zip:
                _cleanup_bundle_files(chunk_bundles)
    os.makedirs(boundary_cache_dir, exist_ok=True)
    precomputed_audits = _load_cached_part_audits(from_audit)
    if precomputed_audits:
        print(f"[⚡] Loaded cached alignments for {len(precomputed_audits)} part(s): {sorted(precomputed_audits.keys())}", flush=True)

    active_covered = covered_ch_set
    pending_stitch_chs = set()
    if split_chapters and not force_existing:
        for ch_n, prev_meta in single_ch_meta.items():
            if explicit_chapters is not None and ch_n not in explicit_chapters:
                continue
            if prev_meta.get("stitched"):
                continue
            prev_est = _estimate_record_duration_sec(prev_meta)
            exp_d = _expected_chapter_duration_sec(chapters.get(ch_n))
            if 0.0 < prev_est < 0.78 * exp_d:
                pending_stitch_chs.add(ch_n)

    # Pre-plan eligible parts and determine exact batch target_chapters without touching Whisper or GDrive for unneeded parts
    prelim_entries = []
    uncovered_ordered = []
    seen_uncovered = set()
    audio_known_all = set()
    selected_scope_chs = set()
    for entry in sorted_items:
        a_it = entry["audio_item"]
        raw_name = a_it.get("name", "")
        part_num, nom_start, nom_end = _extract_part_and_range(raw_name)
        if selected_parts is not None and part_num not in selected_parts:
            continue

        cached_pp = precomputed_audits.get(part_num) if (not audit_only) else None
        if cached_pp and cached_pp.get("chapter_timeline"):
            for x in cached_pp["chapter_timeline"]:
                selected_scope_chs.add(int(x["chapter"]))
        if nom_start is not None and nom_end is not None:
            selected_scope_chs.update(range(nom_start, nom_end + 1))

        if require_cached_audit and (audit_only or not (cached_pp and cached_pp.get("chapter_timeline"))):
            print(f"[→] Skipping part {part_num:03d}: no cached audit (--require-cached-audit disables Whisper).", flush=True)
            continue

        part_known_chs = None
        if cached_pp and cached_pp.get("chapter_timeline"):
            part_known_chs = sorted({int(x["chapter"]) for x in cached_pp["chapter_timeline"]})
        elif nom_start is not None and nom_end is not None:
            part_known_chs = list(range(nom_start, nom_end + 1))

        if part_known_chs:
            audio_known_all.update(part_known_chs)

        part_stitch_targets = set()
        if part_known_chs and pending_stitch_chs:
            boundary_set = {part_known_chs[0], part_known_chs[-1]}
            for c in boundary_set.intersection(pending_stitch_chs):
                prev_sp = (single_ch_meta.get(c) or {}).get("source_part")
                if prev_sp is None or int(prev_sp) != int(part_num):
                    part_stitch_targets.add(c)

        if explicit_chapters is not None and part_known_chs is not None:
            if not any(c in explicit_chapters for c in part_known_chs):
                print(f"[→] Skipping part {part_num:03d} ({nom_start}-{nom_end}): outside requested chapter filter.", flush=True)
                continue

        if not force_existing and not audit_only and part_known_chs:
            check_chs = [c for c in part_known_chs if (explicit_chapters is None or c in explicit_chapters)]
            needs_in_part = [c for c in check_chs if (c not in active_covered or c in part_stitch_targets)]
            if not needs_in_part:
                print(f"[→] Skipping part {part_num:03d} ({nom_start}-{nom_end}): already covered validly on HF.", flush=True)
                audit_report["skipped_existing_parts"].append({"part": part_num, "range": f"{nom_start}-{nom_end}"})
                continue

        if part_known_chs:
            for c in part_known_chs:
                if explicit_chapters is not None and c not in explicit_chapters:
                    continue
                if (force_existing or c not in active_covered) and c not in seen_uncovered:
                    seen_uncovered.add(c)
                    uncovered_ordered.append(c)

        prelim_entries.append((entry, raw_name, part_num, nom_start, nom_end, cached_pp, set(part_known_chs) if part_known_chs else None))

    if missing_mode == "generate":
        if selected_parts is not None and selected_scope_chs:
            lo_sc, hi_sc = min(selected_scope_chs), max(selected_scope_chs)
            candidate_chs = sorted(c for c in (set(chapters.keys()) | selected_scope_chs) if lo_sc <= c <= hi_sc)
        else:
            candidate_chs = sorted(set(chapters.keys()) | audio_known_all)
        uncovered_ordered = []
        seen_uncovered = set()
        for c in candidate_chs:
            if explicit_chapters is not None and c not in explicit_chapters:
                continue
            if (force_existing or c not in active_covered) and c not in seen_uncovered:
                seen_uncovered.add(c)
                uncovered_ordered.append(c)

    target_chapters = set(explicit_chapters) if explicit_chapters is not None else None
    if max_chapters is not None and max_chapters > 0 and not audit_only:
        batch_chs = set(uncovered_ordered[:int(max_chapters)])
        active_stitch_chs = {
            c for c in pending_stitch_chs
            if any(
                item[6] and c in (min(item[6]), max(item[6]))
                and ((single_ch_meta.get(c) or {}).get("source_part") is None or int(single_ch_meta[c]["source_part"]) != int(item[2]))
                for item in prelim_entries
            )
        }
        target_chapters = batch_chs | active_stitch_chs
        if batch_chs:
            print(f"[📦] Daily batch limit={int(max_chapters)}: selected {len(batch_chs)} chapter(s) ({min(batch_chs)}..{max(batch_chs)}).", flush=True)
        else:
            print(f"[📦] Daily batch limit={int(max_chapters)}: 0 remaining uncovered chapters in scope.", flush=True)

    planned_entries = []
    produced_ch_nums: set[int] = set()
    for item in prelim_entries:
        _, _, _, _, _, _, p_chs = item
        if target_chapters is not None and p_chs is not None:
            if not p_chs.intersection(target_chapters):
                continue
        planned_entries.append(item)

    future_chs_after_part = []
    running_future = set()
    for item in reversed(planned_entries):
        future_chs_after_part.append(set(running_future))
        p_chs = item[6]
        if p_chs:
            running_future.update(p_chs if target_chapters is None else p_chs.intersection(target_chapters))
    future_chs_after_part.reverse()

    planned_audio_chs = {int(c) for item in planned_entries if item[6] for c in item[6]}
    expected_in_run = []
    if not audit_only:
        if target_chapters is not None:
            expected_in_run = sorted(
                c for c in target_chapters
                if (selected_parts is None or not selected_scope_chs or (min(selected_scope_chs) <= c <= max(selected_scope_chs)))
                and (force_existing or c not in covered_ch_set)
            )
        elif missing_mode == "generate":
            expected_in_run = list(uncovered_ordered)

    handled_missing_chs: set[int] = set()
    synth_dir = os.path.join(work_dir, "tts_missing")

    def _handle_missing_chapters_up_to(limit_ch: int | None = None, excluded_audio_chs: set[int] = None) -> None:
        nonlocal pending_zip_bundles
        if audit_only or not expected_in_run:
            return
        blocked = excluded_audio_chs or set()
        pending_miss = [
            c for c in expected_in_run
            if c not in handled_missing_chs
            and c not in produced_ch_nums
            and c not in blocked
            and (force_existing or c not in covered_ch_set)
            and (limit_ch is None or c < limit_ch)
        ]
        if not pending_miss:
            return
        audit_report["missed_chapters"].extend(pending_miss)
        if missing_mode == "generate":
            print(
                f"\n[⚡] Missing from cached/source audio ({len(pending_miss)} chapter(s)): {pending_miss}. Synthesizing via TTS...",
                flush=True,
            )
            for miss_ch in pending_miss:
                handled_missing_chs.add(miss_ch)
                if miss_ch not in chapters:
                    print(f"  [!] Skipping Chapter {miss_ch}: chapter text not found.", flush=True)
                    audit_report["skipped_missing_chapters"].append(miss_ch)
                    continue
                try:
                    synth_bundle = _synthesize_missing_chapter_bundle(
                        novel_name=novel_name,
                        ch_num=miss_ch,
                        ch_data=chapters[miss_ch],
                        out_dir=synth_dir,
                    )
                except Exception as syn_err:
                    print(f"  [!] Warning synthesizing Chapter {miss_ch}: {syn_err}", flush=True)
                    synth_bundle = None
                if synth_bundle:
                    produced_ch_nums.add(miss_ch)
                    audit_report["generated_chapters"].append(miss_ch)
                    if upload_hf:
                        if eff_cpz > 0 and split_chapters:
                            pending_zip_bundles.append(synth_bundle)
                            while len(pending_zip_bundles) >= eff_cpz:
                                chunk_bundles = pending_zip_bundles[:eff_cpz]
                                pending_zip_bundles = pending_zip_bundles[eff_cpz:]
                                _flush_bundle_chunk(chunk_bundles, use_zip=True)
                        else:
                            _flush_bundle_chunk([synth_bundle], use_zip=False)
                else:
                    print(
                        f"  [→] Skipping missing Chapter {miss_ch} (TTS synthesis unavailable / no FISH_AUDIO_API_KEY).",
                        flush=True,
                    )
                    audit_report["skipped_missing_chapters"].append(miss_ch)
        else:
            handled_missing_chs.update(pending_miss)
            print(
                f"[→] Skipping {len(pending_miss)} missing chapter(s) absent from cached/source audio: {pending_miss}",
                flush=True,
            )
            audit_report["skipped_missing_chapters"].extend(pending_miss)

    for entry_idx, (entry, raw_name, part_num, nom_start, nom_end, cached_pp, _) in enumerate(planned_entries):
        a_it = entry["audio_item"]
        part_dir = os.path.join(work_dir, f"part_{part_num:03d}")
        os.makedirs(part_dir, exist_ok=True)
        local_mp3 = os.path.join(part_dir, raw_name)
        dl_url = a_it.get("download") or f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={a_it.get('id')}"
        print(f"\n[▶] Part {part_num:03d}: downloading '{raw_name}'...", flush=True)
        _stream_download_with_retry(dl_url, local_mp3, expected_size=a_it.get("size"))

        dur = get_audio_duration(local_mp3) or 0.0
        if cached_pp and cached_pp.get("chapter_timeline"):
            print(f"  [⚡] Reusing verified audit for Part {part_num:03d} ({len(cached_pp['chapter_timeline'])} chapters) — skipping Whisper!", flush=True)
            w_segs = []
            runs, resolved_excl = _resolve_cached_part_audit(cached_pp, chapters, dur)
            non_speech_gaps = list(cached_pp.get("non_speech_gaps") or [])
            audit = {
                "chapter_runs": runs,
                "excluded_spans": resolved_excl,
                "skipped_chapters": list(cached_pp.get("skipped_chapters") or []),
                "anomalies": [],
                "needs_manual_review": bool(cached_pp.get("needs_manual_review", False)),
                "review_reasons": list(cached_pp.get("review_reasons") or []),
            }
        else:
            if require_cached_audit:
                raise RuntimeError(f"Part {part_num:03d} missing cached audit while --require-cached-audit is enabled.")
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
            for r_idx, r in enumerate(runs):
                ch_num = int(r["chapter"])
                if target_chapters is not None and ch_num not in target_chapters:
                    continue
                is_boundary = (r_idx == 0 or r_idx == len(runs) - 1)
                ch_keep = _intersect_intervals(r["start"], r["end"], keep_intervals)
                if not ch_keep:
                    continue
                cur_est_dur = max(0.5, sum(b - a for a, b in ch_keep) - 0.025 * max(0, len(ch_keep) - 1))
                exp_dur = _expected_chapter_duration_sec(chapters.get(ch_num))

                if (
                    r_idx == len(runs) - 1
                    and ch_num in future_chs_after_part[entry_idx]
                    and not force_existing
                    and ch_num not in single_covered_ch_set
                    and cur_est_dur < 0.90 * exp_dur
                ):
                    local_b_cache = os.path.join(boundary_cache_dir, f"ch_{ch_num}.opus")
                    if not _reencode_keep_intervals_to_opus(local_mp3, ch_keep, local_b_cache, bitrate=64):
                        raise RuntimeError(f"Opus encoding failed for {raw_name} Chapter {ch_num}")
                    h_dur = get_audio_duration(local_b_cache) or cur_est_dur
                    single_covered_ch_set.add(ch_num)
                    single_ch_meta[ch_num] = {
                        "chapters": [ch_num],
                        "original_name": f"{novel_name} - Chapter {ch_num}.opus",
                        "source_part": part_num,
                        "duration_sec": h_dur,
                        "_local_opus": local_b_cache,
                    }
                    deferred_boundary_meta[ch_num] = {
                        "ch_num": ch_num,
                        "ch_title": r.get("title"),
                        "ch_data": chapters.get(ch_num),
                        "opus_path": local_b_cache,
                        "source_part": part_num,
                        "raw_name": raw_name,
                    }
                    print(
                        f"  [⧗] Held Part {part_num:03d} trailing boundary Chapter {ch_num} ({h_dur:.1f}s) locally to stitch with next part.",
                        flush=True,
                    )
                    continue

                stitched_opus = None
                if not force_existing and ch_num in single_covered_ch_set:
                    prev_meta = single_ch_meta.get(ch_num)
                    prev_est_dur = _estimate_record_duration_sec(prev_meta)
                    can_try_stitch = (
                        is_boundary
                        and prev_meta is not None
                        and cur_est_dur >= 20.0
                        and prev_est_dur < 0.90 * exp_dur
                    )
                    if not can_try_stitch:
                        print(f"  [→] Chapter {ch_num} already stored individually on HF; skipping.", flush=True)
                        continue

                    prev_opus_path = prev_meta.get("_local_opus")
                    if not prev_opus_path or not os.path.exists(prev_opus_path):
                        prev_path_str = str(prev_meta.get("path") or "")
                        prev_src = prev_path_str if "#offset=" in prev_path_str else (prev_meta.get("direct_url") or prev_path_str)
                        if prev_src:
                            prev_opus_path = os.path.join(part_dir, f".hf_prev_ch_{ch_num}.opus")
                            try:
                                _download_hf_asset(prev_src, prev_opus_path, repo_id=repo_id, token=token)
                            except Exception as dl_e:
                                print(f"  [!] Could not fetch partial Chapter {ch_num} from HF ({dl_e}); skipping.", flush=True)
                                continue
                    if not prev_opus_path or not os.path.exists(prev_opus_path):
                        continue

                    prev_exact_dur = get_audio_duration(prev_opus_path) or prev_est_dur
                    if _should_stitch_boundary_pair(prev_exact_dur, cur_est_dur, exp_dur):
                        cur_frag = os.path.join(part_dir, f".cur_frag_ch_{ch_num}.opus")
                        if not _reencode_keep_intervals_to_opus(local_mp3, ch_keep, cur_frag, bitrate=64):
                            raise RuntimeError(f"Opus encoding failed for {raw_name} Chapter {ch_num}")
                        temp_opus_files.append(cur_frag)
                        cur_exact_dur = get_audio_duration(cur_frag) or cur_est_dur
                        if not _should_stitch_boundary_pair(prev_exact_dur, cur_exact_dur, exp_dur):
                            print(f"  [→] Chapter {ch_num} pair ({prev_exact_dur:.1f}s + {cur_exact_dur:.1f}s vs exp {exp_dur:.1f}s) not split; skipping.", flush=True)
                            continue
                        prev_part = prev_meta.get("source_part")
                        if prev_part is not None:
                            head_is_prev = int(prev_part) < int(part_num)
                        elif r_idx == 0 and len(runs) > 1:
                            head_is_prev = True
                        elif r_idx == len(runs) - 1 and len(runs) > 1:
                            head_is_prev = False
                        else:
                            head_is_prev = (nom_start is not None and ch_num <= nom_start)
                        head_p = prev_opus_path if head_is_prev else cur_frag
                        tail_p = cur_frag if head_is_prev else prev_opus_path
                        stitched_out = os.path.join(part_dir, f".stitched_ch_{ch_num}.opus")
                        if not _concat_opus_fragments(head_p, tail_p, stitched_out, bitrate=64):
                            raise RuntimeError(f"Failed stitching split Chapter {ch_num}")
                        temp_opus_files.append(stitched_out)
                        stitched_opus = stitched_out
                        deferred_boundary_meta.pop(ch_num, None)
                        print(
                            f"  [⇄] Stitched split Chapter {ch_num}: "
                            f"{'prev' if head_is_prev else 'cur'}({prev_exact_dur:.1f}s) + {'cur' if head_is_prev else 'prev'}({cur_exact_dur:.1f}s)",
                            flush=True,
                        )
                    elif prev_exact_dur < 0.45 * cur_est_dur and cur_est_dur >= 0.80 * exp_dur:
                        print(f"  [↻] Replacing undersized HF Chapter {ch_num} ({prev_exact_dur:.1f}s) with full slice ({cur_est_dur:.1f}s).", flush=True)
                    else:
                        print(f"  [→] Chapter {ch_num} already stored cleanly on HF ({prev_exact_dur:.1f}s); skipping.", flush=True)
                        continue
                elif not force_existing and ch_num in covered_ch_set:
                    print(f"  [→] Chapter {ch_num} already covered in existing HF release; skipping.", flush=True)
                    continue

                bundle = _build_complete_chapter_bundle(
                    novel_name=novel_name,
                    author=info.get("author", ""),
                    ch_num=ch_num,
                    ch_title=r.get("title"),
                    ch_data=chapters.get(ch_num),
                    out_dir=part_dir,
                    opus_path=stitched_opus,
                    src_mp3=None if stitched_opus else local_mp3,
                    slice_intervals=None if stitched_opus else ch_keep,
                    whisper_segments=w_segs,
                    raw_run=r,
                    source_part=part_num,
                    is_stitched=bool(stitched_opus),
                    bitrate=64,
                    err_label=f"{raw_name} Chapter {ch_num}",
                )
                deferred_boundary_meta.pop(ch_num, None)
                if not (upload_hf and eff_cpz > 0 and split_chapters):
                    temp_opus_files.append(bundle["audio_path"])
                part_bundles.append(bundle)
                produced_ch_nums.add(ch_num)

                # Cache boundary chapter state within slice before temp files are cleaned
                b_dur = (bundle.get("extra_meta") or {}).get("duration_sec", cur_est_dur)
                local_b_cache = None
                if is_boundary and b_dur < 0.92 * exp_dur:
                    local_b_cache = os.path.join(boundary_cache_dir, f"ch_{ch_num}.opus")
                    shutil.copy2(bundle["audio_path"], local_b_cache)
                single_covered_ch_set.add(ch_num)
                single_ch_meta[ch_num] = {
                    "chapters": [ch_num],
                    "original_name": os.path.basename(bundle["audio_path"]),
                    "source_part": part_num,
                    "duration_sec": b_dur,
                    "_local_opus": local_b_cache,
                }
            part_summary["chapters_split"] = True
            part_summary["chapter_files_generated"] = len(part_bundles)
            part_summary["uploaded_chapters"] = [int(b["chapter_range"]) for b in part_bundles if str(b.get("chapter_range", "")).isdigit()]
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
            produced_ch_nums.update(int(r["chapter"]) for r in runs)
            part_summary["chapters_split"] = False

        if runs:
            _handle_missing_chapters_up_to(
                limit_ch=min(int(r["chapter"]) for r in runs),
                excluded_audio_chs=planned_audio_chs,
            )

        if upload_hf and part_bundles:
            if eff_cpz > 0 and split_chapters:
                pending_zip_bundles.extend(part_bundles)
                while len(pending_zip_bundles) >= eff_cpz:
                    chunk_bundles = pending_zip_bundles[:eff_cpz]
                    pending_zip_bundles = pending_zip_bundles[eff_cpz:]
                    _flush_bundle_chunk(chunk_bundles, use_zip=True)
            else:
                _flush_bundle_chunk(part_bundles, use_zip=False)

        # Clean large MP3/Opus files between parts to save disk space and checkpoint immediately
        for fp in (local_mp3, *temp_opus_files):
            try:
                if os.path.exists(fp):
                    os.remove(fp)
            except Exception:
                pass
        _flush_outputs()

    # Safety net: if any trailing boundary fragment was held locally but not consumed by a subsequent part, include it cleanly
    if upload_hf and not audit_only and deferred_boundary_meta:
        leftover_bundles = []
        for ch_n, dm in sorted(deferred_boundary_meta.items()):
            if os.path.exists(dm["opus_path"]):
                leftover_bundles.append(_build_complete_chapter_bundle(
                    novel_name=novel_name,
                    author=info.get("author", ""),
                    ch_num=ch_n,
                    ch_title=dm.get("ch_title"),
                    ch_data=dm.get("ch_data"),
                    out_dir=os.path.join(boundary_cache_dir, f"fallback_{ch_n}"),
                    opus_path=dm["opus_path"],
                    source_part=dm.get("source_part"),
                    bitrate=64,
                    err_label=f"{dm.get('raw_name', '')} Chapter {ch_n}",
                ))
        if leftover_bundles:
            produced_ch_nums.update(
                int(b["chapter_range"]) for b in leftover_bundles if str(b.get("chapter_range", "")).isdigit()
            )
            if eff_cpz > 0 and split_chapters:
                pending_zip_bundles.extend(leftover_bundles)
            else:
                _flush_bundle_chunk(leftover_bundles, use_zip=False)

    _handle_missing_chapters_up_to(limit_ch=None, excluded_audio_chs=set())

    if upload_hf and not audit_only and pending_zip_bundles:
        pending_zip_bundles.sort(
            key=lambda b: (0, int(str(b.get("chapter_range", ""))))
            if str(b.get("chapter_range", "")).isdigit()
            else (1, str(b.get("chapter_range", "")))
        )
        while pending_zip_bundles:
            chunk_bundles = pending_zip_bundles[:eff_cpz]
            pending_zip_bundles = pending_zip_bundles[eff_cpz:]
            is_solo_single = flush_state["zip_batches"] == 0 and len(chunk_bundles) == 1 and eff_cpz > 1
            _flush_bundle_chunk(chunk_bundles, use_zip=not is_solo_single)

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
        f"- **Missed Chapters:** {audit_report.get('missed_chapters', [])}",
        f"- **Generated Chapters (TTS):** {audit_report.get('generated_chapters', [])}",
        f"- **Skipped Missing Chapters:** {audit_report.get('skipped_missing_chapters', [])}",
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


def _bundle_stem_from_record(rec: dict) -> str:
    orig = str((rec or {}).get("original_name") or "")
    return re.sub(r"\.(?:opus|mp3|m4a)$", "", orig, flags=re.I)


def _record_belongs_to_stem(rec: dict, stem: str, audio_orig_name: str) -> bool:
    orig = str((rec or {}).get("original_name") or "")
    if not orig or not stem:
        return False
    return orig == audio_orig_name or orig.startswith(stem + "_")


def _resolve_cross_slice_boundary_duplicates(
    novel_name: str,
    recs: list[dict],
    repo_id: str,
    token: str,
    chapters_zip: str = None,
) -> list[dict]:
    """
    Deduplicates and stitches single-chapter audio bundles that collided across parallel
    matrix slices (e.g., Part 9 tail + Part 10 head sharing a split boundary chapter).
    """
    by_ch = defaultdict(list)
    for r in recs:
        if isinstance(r, dict) and r.get("role") == "chapter_audio":
            chs = r.get("chapters") or []
            if len(chs) == 1:
                by_ch[int(chs[0])].append(r)

    dup_chs = {ch: lst for ch, lst in by_ch.items() if len(lst) > 1}
    if not dup_chs:
        return recs

    chapters = None
    info = get_novel_info(novel_name)
    out_recs = list(recs)

    with tempfile.TemporaryDirectory() as tmpdir:
        for ch_num, cand_list in sorted(dup_chs.items()):
            ordered = sorted(
                cand_list,
                key=lambda x: (
                    int(x["source_part"]) if x.get("source_part") is not None else 0,
                    str(x.get("uploaded_at") or ""),
                ),
            )
            winner_records = None
            winner_old_audio = None

            if len(ordered) >= 2:
                head_rec = ordered[0]
                tail_rec = ordered[-1]
                p_h = head_rec.get("source_part")
                p_t = tail_rec.get("source_part")
                if p_h is not None and p_t is not None and int(p_h) < int(p_t):
                    h_path = os.path.join(tmpdir, f"ch_{ch_num}_head.opus")
                    t_path = os.path.join(tmpdir, f"ch_{ch_num}_tail.opus")
                    try:
                        _download_hf_asset(head_rec.get("direct_url") or head_rec.get("path"), h_path, repo_id=repo_id, token=token)
                        _download_hf_asset(tail_rec.get("direct_url") or tail_rec.get("path"), t_path, repo_id=repo_id, token=token)
                        dur_h = get_audio_duration(h_path) or _estimate_record_duration_sec(head_rec)
                        dur_t = get_audio_duration(t_path) or _estimate_record_duration_sec(tail_rec)
                        if chapters is None:
                            chapters, _ = load_all_novel_chapters(novel_name, chapters_zip=chapters_zip, cache_dir=tmpdir)
                            ensure_novel_assets(novel_name, target_dir="./novel")
                            ensure_novel_font(novel_name, target_dir="./fonts")
                        ch_data = chapters.get(ch_num)
                        exp_dur = _expected_chapter_duration_sec(ch_data)
                        if _should_stitch_boundary_pair(dur_h, dur_t, exp_dur):
                            stitched_p = os.path.join(tmpdir, f"ch_{ch_num}_stitched.opus")
                            if _concat_opus_fragments(h_path, t_path, stitched_p, bitrate=64):
                                bundle = _build_complete_chapter_bundle(
                                    novel_name=novel_name,
                                    author=info.get("author", ""),
                                    ch_num=ch_num,
                                    ch_title=(ch_data or {}).get("title") or f"Chapter {ch_num}",
                                    ch_data=ch_data,
                                    out_dir=os.path.join(tmpdir, f"bundle_{ch_num}"),
                                    opus_path=stitched_p,
                                    source_part=int(p_t),
                                    bitrate=64,
                                    err_label=f"{novel_name} Chapter {ch_num}",
                                )
                                res_map = upload_bundle_to_hf(
                                    audio_path=bundle["audio_path"],
                                    cover_path=bundle["cover_path"],
                                    subtitles_path=bundle["subtitles_path"],
                                    timeline_path=bundle["timeline_path"],
                                    srt_path=bundle["srt_path"],
                                    lrc_path=bundle["lrc_path"],
                                    repo_id=repo_id,
                                    token=token,
                                    path_in_repo=novel_name,
                                    series_title=novel_name,
                                    chapter_range=str(ch_num),
                                    package_as_zip=False,
                                    defer_index=True,
                                    extra_meta=bundle.get("extra_meta"),
                                )
                                winner_records = res_map.get("all", [])
                                print(
                                    f"[⇄] [Merge] Stitched cross-slice Chapter {ch_num} "
                                    f"(Part {p_h} {dur_h:.1f}s + Part {p_t} {dur_t:.1f}s)",
                                    flush=True,
                                )
                    except Exception as st_e:
                        print(f"[!] Cross-slice stitch failed for Ch {ch_num}: {st_e}", flush=True)

            if winner_records is None:
                best_rec = max(ordered, key=lambda r: (_estimate_record_duration_sec(r), float(r.get("size_mb") or 0.0)))
                winner_old_audio = best_rec

            # Strip all duplicate records for this chapter stem, then re-insert winner
            stems = {(_bundle_stem_from_record(r), str(r.get("original_name") or "")) for r in cand_list}
            if winner_records is not None:
                out_recs = [
                    r for r in out_recs
                    if not any(_record_belongs_to_stem(r, st, a_orig) for st, a_orig in stems)
                ]
                out_recs.extend(winner_records)
            else:
                kept_ids = {winner_old_audio.get("id")}
                w_stem = _bundle_stem_from_record(winner_old_audio)
                w_orig = str(winner_old_audio.get("original_name") or "")
                filtered = []
                seen_best_roles = set()
                for r in out_recs:
                    if not any(_record_belongs_to_stem(r, st, a_orig) for st, a_orig in stems):
                        filtered.append(r)
                    elif r.get("id") in kept_ids or (
                        _record_belongs_to_stem(r, w_stem, w_orig) and r.get("uploaded_at") == winner_old_audio.get("uploaded_at")
                    ):
                        rk = (r.get("role"), r.get("original_name"))
                        if rk not in seen_best_roles:
                            seen_best_roles.add(rk)
                            filtered.append(r)
                out_recs = filtered
    return out_recs


def repair_split_chapter_on_hf(
    novel_name: str,
    chapter_num: int,
    head_path_in_repo: str,
    tail_path_in_repo: str,
    repo_id: str = "ausable14/DB",
    chapters_zip: str = None,
    work_dir: str = None,
) -> list[dict]:
    """Downloads two split HF .dat Opus fragments, stitches head + tail, and updates db.json."""
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN is required to repair HF split chapters.")

    work_dir = work_dir or tempfile.mkdtemp(prefix=f"repair_ch_{chapter_num}_")
    os.makedirs(work_dir, exist_ok=True)
    chapters, _ = load_all_novel_chapters(novel_name, chapters_zip=chapters_zip, cache_dir=work_dir)
    info = get_novel_info(novel_name)
    ensure_novel_assets(novel_name, target_dir="./novel")
    ensure_novel_font(novel_name, target_dir="./fonts")

    head_local = os.path.join(work_dir, f"ch_{chapter_num}_head.opus")
    tail_local = os.path.join(work_dir, f"ch_{chapter_num}_tail.opus")
    stitched_local = os.path.join(work_dir, f"ch_{chapter_num}_stitched.opus")
    _download_hf_asset(head_path_in_repo, head_local, repo_id=repo_id, token=token)
    _download_hf_asset(tail_path_in_repo, tail_local, repo_id=repo_id, token=token)

    dur_h = get_audio_duration(head_local) or 0.0
    dur_t = get_audio_duration(tail_local) or 0.0
    print(f"[⇄] Stitching HF Chapter {chapter_num}: {head_path_in_repo} ({dur_h:.2f}s) + {tail_path_in_repo} ({dur_t:.2f}s)", flush=True)
    if not _concat_opus_fragments(head_local, tail_local, stitched_local, bitrate=64):
        raise RuntimeError(f"Failed stitching HF blobs for {novel_name} Chapter {chapter_num}")

    ch_data = chapters.get(int(chapter_num))
    bundle = _build_complete_chapter_bundle(
        novel_name=novel_name,
        author=info.get("author", ""),
        ch_num=int(chapter_num),
        ch_title=(ch_data or {}).get("title") or f"Chapter {chapter_num}",
        ch_data=ch_data,
        out_dir=work_dir,
        opus_path=stitched_local,
        bitrate=64,
        err_label=f"{novel_name} Chapter {chapter_num}",
    )
    res_map = upload_bundle_to_hf(
        audio_path=bundle["audio_path"],
        cover_path=bundle["cover_path"],
        subtitles_path=bundle["subtitles_path"],
        timeline_path=bundle["timeline_path"],
        srt_path=bundle["srt_path"],
        lrc_path=bundle["lrc_path"],
        repo_id=repo_id,
        token=token,
        path_in_repo=novel_name,
        series_title=novel_name,
        chapter_range=str(chapter_num),
        package_as_zip=False,
        defer_index=False,
        extra_meta=bundle.get("extra_meta"),
    )
    return res_map.get("all", [])


def merge_collected_records(records_dir: str, repo_id: str = "ausable14/DB", target_novel: str = None, chapters_zip: str = None) -> dict:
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
            recs = _resolve_cross_slice_boundary_duplicates(
                novel_name=n_name,
                recs=recs,
                repo_id=repo_id,
                token=token,
                chapters_zip=chapters_zip,
            )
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
    parser.add_argument("--chapters", help="Optional comma/range filter of chapter numbers to generate/upload (e.g. '1-100')")
    parser.add_argument("--max-chapters", type=int, default=None, help="Maximum uncovered chapters to generate/upload in this run (e.g. 100)")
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
    parser.add_argument("--stitch-hf-pair", nargs=4, metavar=("NOVEL", "CHAPTER", "HEAD_PATH", "TAIL_PATH"), help="Stitch two split HF .dat Opus fragments into a single complete chapter release")
    parser.add_argument("--split-chapters", action="store_true", dest="split_chapters", default=True, help="Split aligned audiobooks into individual chapter-by-chapter releases (default)")
    parser.add_argument("--merged", action="store_false", dest="split_chapters", help="Upload a single multi-chapter compilation per part instead of splitting per chapter")
    parser.add_argument("--from-audit", action="append", help="Precomputed audit JSON file(s) or directory to reuse chapter_timeline & excluded_spans without re-running Whisper")
    parser.add_argument("--require-cached-audit", action="store_true", help="Skip any part lacking a cached timeline instead of running Whisper")
    parser.add_argument("--chapters-per-zip", type=int, default=None, help="Chapters per uncompressed ZIP bundle (default from config.json, 0 = upload loose per-chapter files)")
    parser.add_argument("--upload-telegram", action="store_true", help="Also upload created multi-chapter ZIP bundles to Telegram")
    parser.add_argument("--missing-chapters", choices=["skip", "generate"], default="skip", help="How to handle chapters absent from source/cached audio: skip cleanly or synthesize via TTS")
    args = parser.parse_args()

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

    if args.stitch_hf_pair:
        st_novel, st_ch, st_head, st_tail = args.stitch_hf_pair
        st_res = repair_split_chapter_on_hf(
            novel_name=st_novel,
            chapter_num=int(st_ch),
            head_path_in_repo=st_head,
            tail_path_in_repo=st_tail,
            repo_id=args.repo,
            chapters_zip=ch_zip,
            work_dir=args.work_dir,
        )
        print(json.dumps({"repaired": len(st_res), "records": st_res}, indent=2))
        sys.exit(0)

    if args.merge_records_dir:
        res = merge_collected_records(args.merge_records_dir, repo_id=args.repo, target_novel=args.novel, chapters_zip=ch_zip)
        print(json.dumps(res, indent=2))
        sys.exit(0)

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
        chapters_filter=args.chapters,
        max_chapters=args.max_chapters,
        require_cached_audit=args.require_cached_audit,
        chapters_per_zip=args.chapters_per_zip,
        upload_telegram=args.upload_telegram,
        missing_chapters_mode=args.missing_chapters,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
