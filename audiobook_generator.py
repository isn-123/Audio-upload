#!/usr/bin/env python3
"""
Advanced Fish Audio S2.1 Audiobook Generator
Converts HTML, TXT, or ZIP novel chapters into studio-mastered audiobooks.
Features:
- Lossless WAV chunk synthesis with audio validation & retries
- Narration-aware text expansion (currency, symbols, stutters, stats, scene breaks)
- Fish Audio S2.1 inline [expression] tags applied after sanitization
- FFmpeg chunk conditioning, deterministic pauses & two-pass EBU R128 (-16 LUFS) mastering
- Single-pass final Opus/MP3 encoding (zero double-lossy compression)
- Sentence-level synced subtitles (_subtitles.json, .srt, .lrc) + optional Whisper alignment
- Cover art & metadata embedding
"""

import argparse
import concurrent.futures
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
import xml.etree.ElementTree as ET

import requests
from bs4 import BeautifulSoup

from audio_mastering import (
    align_subtitles_with_whisper,
    assemble_and_master_chapter,
    build_sentence_subtitles,
    validate_audio_bytes,
)
from audio_utils import (
    embed_chapters_into_audio,
    embed_cover_in_audio,
    generate_lrc_from_subtitles,
    generate_srt_from_subtitles,
    get_audio_duration,
    load_config,
)
from cover_generator import (
    extract_episode_subtitle,
    generate_chapter_thumbnail,
    wrap_text_lines,
)


class Color:
    PURPLE = "\033[95m"
    CYAN = "\033[96m"
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"
    END = "\033[0m"


OK = f"{Color.GREEN}[✓]{Color.END}"
INFO = f"{Color.BLUE}[i]{Color.END}"
WARN = f"{Color.YELLOW}[!]{Color.END}"
ERR = f"{Color.RED}[✗]{Color.END}"
SKIP = f"{Color.CYAN}[→]{Color.END}"
TTS = f"{Color.PURPLE}[TTS]{Color.END}"

S2_EXPRESSION_TAGS = (
    "whispering",
    "chuckle",
    "laughing",
    "shouting",
    "sad",
    "angry",
    "excited",
    "sigh",
    "gasping",
    "calm",
    "serious",
)

_ROMAN_MAP = {
    "II": "2",
    "III": "3",
    "IV": "4",
    "V": "5",
    "VI": "6",
    "VII": "7",
    "VIII": "8",
    "IX": "9",
    "X": "10",
    "XI": "11",
    "XII": "12",
}

_BOILERPLATE_LINE_RE = re.compile(
    r"^(?:"
    r"(?:Author|Translator|TL|PR|Editor|Erdiul)[’']?s?\s*Note\b.*|"
    r".*(?:discord\.gg|patreon\.com|Guilty Guild|visit our discord|AllNovelFull|novgo\.net|Read latest chapters at|NovelBin|LightNovelPub).*|"
    r"(?:Previous|Next)\s+Chapter\b.*|"
    r"Table\s+of\s+Contents\b.*"
    r")$",
    re.I,
)


def is_scene_break(line: str) -> bool:
    """Detects visual scene divider lines such as ***, ---, ===, ~~~, or ◆ ◆ ◆."""
    if not line:
        return False
    s = line.strip()
    if not s:
        return False
    if re.match(r"^[*\-_=~#★◆■●✦✧•·\s]{3,}$", s) and re.search(r"[*\-_=~#★◆■●✦✧•·]", s):
        return True
    if re.match(r"^[+\-|/_=\\~*#]{3,}$", s):
        return True
    return False


def _normalize_title_cmp(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text or "").lower())


def clean_text(text: str, preserve_s2_tags: bool = False) -> str:
    """
    Universal Narration Text Sanitizer for Fish Audio S2.1 TTS.
    Converts formatting, currency, symbols, stats, stutters, and system boxes
    into natural spoken English while removing non-spoken noise.
    """
    if not text:
        return ""

    # Protect valid Fish Audio S2.1 inline tags ONLY when explicitly requested
    protected_tags = {}
    if preserve_s2_tags:
        tag_union = "|".join(re.escape(t) for t in S2_EXPRESSION_TAGS)
        def _protect(m):
            key = f"__S2TAG_{len(protected_tags)}__"
            protected_tags[key] = f"[{m.group(1).lower()}]"
            return key
        text = re.sub(rf"\[\s*({tag_union})\s*\]", _protect, text, flags=re.I)

    # 1. Unescape HTML & strip raw tags / URLs / emails
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", "", text)

    # 2. Remove scraper hashes, author/translator notes, and promo boilerplate
    text = re.sub(r"\b[a-f0-9]{16,64}\b", "", text, flags=re.I)
    text = re.sub(r"^(?:Author|Translator|TL|PR|Editor|Erdiul)[’']?s?\s*Note\b.*$", "", text, flags=re.I | re.MULTILINE)
    text = re.sub(r"^.*(?:discord\.gg|patreon\.com|Guilty Guild|visit our discord|AllNovelFull|novgo\.net|Read latest chapters at).*$", "", text, flags=re.I | re.MULTILINE)
    text = re.sub(r"\[\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\][^\n]*", "", text, flags=re.I)
    text = re.sub(r"\(\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\)[^\n]*", "", text, flags=re.I)

    # 3. Strip ASCII borders & convert scene dividers to clean line breaks
    text = re.sub(r"^[ \t]*[+\-|/_=\\~*#]{3,}[ \t]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"^[ \t]*[*\-_=~#★◆■●✦✧•·\s]{3,}[ \t]*$", "\n", text, flags=re.MULTILINE)

    # 4. Natural spoken expansions for webnovel / LitRPG symbols
    # Currency: $1,250.50 -> 1250 dollars and 50 cents | $100 -> 100 dollars
    def _expand_currency(match):
        sym, num_str = match.group(1), match.group(2).replace(",", "")
        unit_map = {"$": ("dollar", "dollars", "cent", "cents"),
                    "€": ("euro", "euros", "cent", "cents"),
                    "£": ("pound", "pounds", "pence", "pence"),
                    "¥": ("yen", "yen", "", "")}
        sg, pl, sub_sg, sub_pl = unit_map.get(sym, ("dollar", "dollars", "cent", "cents"))
        if "." in num_str and sub_sg:
            whole, frac = num_str.split(".", 1)
            frac = (frac + "0")[:2]
            w_val = int(whole) if whole.isdigit() else 0
            f_val = int(frac) if frac.isdigit() else 0
            w_unit = sg if w_val == 1 else pl
            if f_val > 0:
                f_unit = sub_sg if f_val == 1 else sub_pl
                return f"{whole} {w_unit} and {f_val} {f_unit}"
            return f"{whole} {w_unit}"
        val = int(num_str) if num_str.isdigit() else 2
        return f"{num_str} {sg if val == 1 else pl}"

    text = re.sub(r"([$€£¥])\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)", _expand_currency, text)

    # Ampersands, multipliers, ranking hashes
    text = re.sub(r"\s*&\s*", " and ", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*×", r"\1 times", text)
    text = re.sub(r"(?<!0)\b(\d+)\s*[xX](?=\s|[.,!?;:]|$)", r"\1 times", text)
    text = re.sub(r"×", " times ", text)
    text = re.sub(r"#(\d+)", r"number \1", text)

    # Ratios/stats (e.g. HP: 100/100 -> 100 out of 100), avoiding 3-part dates like 2026/11/30
    text = re.sub(r"(?<![\d/])(\d+)\s*/\s*(\d+)(?![\d/])", r"\1 out of \2", text)
    text = re.sub(r"(\d+(?:\.\d+)?)%", r"\1 percent", text)

    # Rank/grade + and - (S+, F-) and numeric modifiers (+50, -20, 100+)
    text = re.sub(r"\b([A-GS])\s*\+", r"\1 plus", text)
    text = re.sub(r"\b([A-GS])\s*-(?=\s|[.,:;!]|$)", r"\1 minus", text)
    text = re.sub(r"(\d+)\+(?=\s|[.,!?;:]|$)", r"\1 plus", text)
    text = re.sub(r"(^|\s)\+(\d+)", r"\1plus \2", text)
    text = re.sub(r"(^|\s)-(\d+)", r"\1minus \2", text)

    # Roman numerals ONLY when preceded by structural title/tier keywords (never touches pronoun "I")
    text = re.sub(
        r"\b(Volume|Vol\.?|Part|Act|Book|Tier|Rank|Grade|Floor|Stage|Circle|Phase|Chapter|King|Queen|Emperor)\s+(XII|XI|IX|VIII|VII|VI|IV|III|II|V|X)\b",
        lambda m: f"{m.group(1)} {_ROMAN_MAP.get(m.group(2).upper(), m.group(2))}",
        text,
    )

    # Normalize stuttered dialogue hyphens gently only when multi-char or leave single-letter stutter intact
    # so Fish Audio reads "W-What?!" naturally instead of spelling out "double-u".
    text = re.sub(r"\b([A-Za-z])-(\1[A-Za-z]*)\b", r"\1-\2", text)

    # Strip leading decorative list bullets (--], --->)
    text = re.sub(r"^[ \t]*[-=~*#+]{2,}[\]>)]\s*", "", text, flags=re.MULTILINE)

    # 5. Strip existing raw stage-direction tags from source HTML/TXT before our expression injector runs
    emotion_keywords = r"whispering|laughing|shouting|sad|angry|excited|crying|sighing|sigh|chuckle|gasping|growling|screaming|calm|serious"
    text = re.sub(r"[\[\(]\s*(?:" + emotion_keywords + r")\s*[\]\)]", "", text, flags=re.I)

    # 6. Convert system/skill brackets cleanly into spoken phrasing
    bracket_pairs = [
        (r"\[([^\]\n]+)\]", r"\1, "),
        (r"\{([^\}\n]+)\}", r"\1, "),
        (r"<([^>\n]+)>", r"\1, "),
        (r"【([^】\n]+)】", r"\1, "),
        (r"『([^』\n]+)』", r"\1, "),
        (r"《([^》\n]+)》", r"\1, "),
        (r"〈([^〉\n]+)〉", r"\1, "),
        (r"「([^」\n]+)」", r'"\1"'),
        (r"⟨([^⟩\n]+)⟩", r"\1, "),
        (r"〔([^〕\n]+)〕", r"\1, "),
        (r"〖([^〗\n]+)〗", r"\1, "),
        (r"〘([^〙\n]+)〙", r"\1, "),
    ]
    for pattern, repl in bracket_pairs:
        text = re.sub(pattern, repl, text)

    # 7. Strip markdown formatting & convert soft trailing tilde (~) into gentle pause
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", text)
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"~+", ", ", text)

    # 8. Universal character allowlist (keeps letters, digits, whitespace, spoken punctuation)
    text = re.sub(r"[^\w\s.,!?:;'\"“”‘’—–\-\…\(\)]", " ", text)

    # 9. Resolve conflicting punctuation pairs (e.g. ",." -> ".", ",:" -> ":")
    text = re.sub(r",\s*:", ":", text)
    text = re.sub(r",\s*;", ";", text)
    text = re.sub(r",\s*\.", ".", text)
    text = re.sub(r",\s*!", "!", text)
    text = re.sub(r",\s*\?", "?", text)

    # 10. Clean ellipsis & repeated punctuation while preserving natural hesitation pauses
    text = re.sub(r"(^|\n)\s*(\.{2,}|\…+)\s*", r"\1", text)
    text = re.sub(r"([!?])\s*(\.{2,}|\…+)", r"\1", text)
    text = re.sub(r"\.{4,}|\…+", "...", text)
    text = re.sub(r"(?<!\.)\.\.(?!\.)", "...", text)
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\?{2,}", "?", text)
    text = re.sub(r",+", ",", text)
    text = re.sub(r"([.!?])\s*,+", r"\1", text)
    text = re.sub(r",\s*([.!?])", r"\1", text)
    text = re.sub(r":+", ":", text)
    text = re.sub(r";+", ";", text)
    text = re.sub(r"[-—–]{2,}", "—", text)

    # 11. Normalize spaces around punctuation (preserve "..." before words/opening quotes cleanly, never before closing quotes)
    text = re.sub(r"\s+([.,!?:;])", r"\1", text)
    text = re.sub(r"(\.\.\.)(?=[A-Za-z0-9“‘])", r"\1 ", text)
    text = re.sub(r"(?<!\.)([.,!?:;])(?=[A-Za-z])", r"\1 ", text)

    # 12. Collapse excess whitespace
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)

    result = text.strip()
    if protected_tags:
        for key, tag_val in protected_tags.items():
            result = result.replace(key, tag_val)
    return result


def clean_display_text(text: str) -> str:
    """
    Sanitizes text strictly for VISUAL DISPLAY in subtitles/LRC/Reading View,
    preserving 100% of authentic novel punctuation and character spellings.
    """
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\S+", "", text)
    text = re.sub(r"\b[a-f0-9]{16,64}\b", "", text, flags=re.I)
    text = re.sub(r"^(?:Author|Translator|TL|PR|Editor|Erdiul)[’']?s?\s*Note\b.*$", "", text, flags=re.I | re.MULTILINE)
    text = re.sub(r"^.*(?:discord\.gg|patreon\.com|Guilty Guild|visit our discord|AllNovelFull|novgo\.net|Read latest chapters at).*$", "", text, flags=re.I | re.MULTILINE)
    text = re.sub(r"\[\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\][^\n]*", "", text, flags=re.I)
    text = re.sub(r"\(\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\)[^\n]*", "", text, flags=re.I)
    text = re.sub(r"^[ \t]*[+\-|/_=\\~*#]{4,}[ \t]*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def inject_expressions(paragraph: str, intensity: str = "balanced") -> str:
    """
    Contextually injects Fish Audio S2.1-pro inline bracket expression tags ([whispering],
    [chuckle], [laughing], [shouting], [sad], [sigh], [angry], [gasping], [excited])
    into dialogue based on the surrounding narrative window.
    Must run AFTER clean_text() so tags are preserved intact for Fish Audio S2.1.
    """
    if not paragraph or intensity == "off":
        return paragraph

    dialogue_pattern = re.compile(r'([\"“])([^\"”]+?)([\"”])')
    matches = list(dialogue_pattern.finditer(paragraph))
    if not matches:
        return paragraph

    emotion_maps = [
        ("whispering", ["whisper", "murmur", "mutter", "mumble", "under his breath", "under her breath", "quietly", "softly"]),
        ("chuckle", ["chuckle", "snicker", "giggle", "smirk", "grin"]),
        ("laughing", ["laugh", "cackle", "burst out", "roared with laughter", "haha"]),
        ("shouting", ["shout", "yell", "roar", "scream", "bellow", "cry out", "holler", "barked"]),
        ("sigh", ["sigh", "exhaled heavily", "let out a long breath"]),
        ("sad", ["cry", "sob", "groan", "weep", "sadly", "dejected", "voice broke", "sorrow"]),
        ("angry", ["growl", "snarl", "snap", "angrily", "furious", "rage", "seethed"]),
        ("gasping", ["gasp", "pant", "breathless"]),
        ("excited", ["thrill", "excited", "eager", "exclaimed"]),
    ]

    max_tags = 1 if intensity == "subtle" else 2
    injected_count = 0
    last_tag = None

    out_parts = []
    last_end = 0

    for match in matches:
        start, end = match.span()
        out_parts.append(paragraph[last_end:start])

        open_q, inner, close_q = match.group(1), match.group(2), match.group(3)
        # Skip if already tagged or very short interjection
        if re.match(r"^\s*\[[a-z]+\]", inner, re.I) or injected_count >= max_tags:
            out_parts.append(match.group(0))
            last_end = end
            continue

        # Inspect ±160 chars outside this specific quote
        ctx_before = paragraph[max(0, start - 160):start]
        ctx_after = paragraph[end:min(len(paragraph), end + 160)]
        local_narrative = (ctx_before + " " + ctx_after).lower()

        detected = None
        for emotion, keywords in emotion_maps:
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw), local_narrative):
                    detected = emotion
                    break
            if detected:
                break

        if detected and detected != last_tag and len(inner.split()) >= 2:
            out_parts.append(f"{open_q}[{detected}] {inner}{close_q}")
            injected_count += 1
            last_tag = detected
        else:
            out_parts.append(match.group(0))

        last_end = end

    out_parts.append(paragraph[last_end:])
    return "".join(out_parts)


def slugify(text: str) -> str:
    """Converts a string to a clean URL slug."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s-]", "", text)
    text = re.sub(r"[\s-]+", "-", text)
    return text.strip("-")


def download_novel_poster(series_title, cache_dir):
    """Attempts to download the official novel poster image from Nyx Scans based on title."""
    slug = slugify(series_title)
    url = f"https://nyxscans.com/series/{slug}/"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        res = requests.get(url, headers=headers, timeout=10)
        if res.status_code == 200:
            soup = BeautifulSoup(res.text, "html.parser")
            for img in soup.find_all("img"):
                src = img.get("src") or img.get("data-src") or ""
                alt = img.get("alt") or ""
                if "featured" in src or "series" in src or alt.lower() in ["background", series_title.lower()]:
                    img_res = requests.get(src, headers=headers, timeout=10)
                    if img_res.status_code == 200:
                        ext = ".png" if src.endswith(".png") else ".jpg"
                        poster_path = os.path.join(cache_dir, f"base_poster{ext}")
                        with open(poster_path, "wb") as f:
                            f.write(img_res.content)
                        return poster_path
    except Exception as e:
        print(f"Warning: Failed to fetch poster from Nyx Scans: {e}")
    return None


def sanitize_filename_component(text: str) -> str:
    """Sanitizes a metadata field for use in a clean filename without underscores for colons."""
    if not text:
        return ""
    cleaned = re.sub(r"\s*:\s*", " - ", str(text))
    cleaned = re.sub(r'[\/\\\*\?"<>\|]', "_", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" .")
    return cleaned


def generate_cover_image(
    series_title,
    chapter_title,
    chapter_number,
    author,
    output_jpg_path,
    cache_dir,
    input_dir=None,
    part_num=None,
    total_parts=None,
):
    """Generates a 1280x720 stylized audiobook cover image using the novel's custom font."""
    return generate_chapter_thumbnail(
        series_title=series_title,
        chapter_title=chapter_title,
        chapter_number=chapter_number,
        author=author,
        output_path=output_jpg_path,
        cache_dir=cache_dir,
        input_dir=input_dir,
        part_num=part_num,
        total_parts=total_parts,
    )


def split_into_sentences(text: str) -> list:
    """
    Splits text into natural sentences while avoiding erroneous splits on abbreviations,
    decimals, ellipses mid-utterance, or quoted dialogue transitions.
    """
    if not text or not text.strip():
        return []
    abbreviations = (
        r"(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bProf\.)(?<!\bSr\.)(?<!\bJr\.)(?<!\bSt\.)(?<!\bvs\.)"
        r"(?<!\betc\.)(?<!\beg\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\b\d\.)(?<!\b\d\d\.)(?<!\s[A-Za-z]\.\.)"
    )
    sentence_end = re.compile(
        r"(?:" + abbreviations + r"(?<=[.!?…])|(?<=[.!?…][\"”\'\)]))\s+(?=[A-Z0-9\"“‘\'\[\(])"
    )
    sentences = sentence_end.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _join_spoken_continuously(segments: list) -> str:
    """
    Joins consecutive spoken paragraphs with `\\n\\n` so Fish Audio S2.1 produces natural
    paragraph breath pauses and unhurried cadence (matching YouTube-upload), while
    normalizing dangling paragraph-end commas/colons into periods.
    """
    out = []
    for seg in segments:
        s = (seg or "").strip()
        if not s:
            continue
        if out:
            prev = out[-1].rstrip()
            if prev.endswith((",", ";", ":", "-", "–")):
                prev = prev[:-1].rstrip()
            if prev and not prev.endswith((".", "!", "?", "…")):
                if not (prev.endswith(('"', "”", "'", "’")) and len(prev) >= 2 and prev[-2] in ".!?…"):
                    prev = prev + "."
            out[-1] = prev
        out.append(s)
    return "\n\n".join(out)


def build_chunks_with_metadata(
    paragraphs: list,
    paragraphs_display: list = None,
    max_words: int = 3000,
    expressions: bool = False,
    expression_intensity: str = "subtle",
    min_words: int = 120,
) -> list:
    """
    Builds ordered TTS chunk records preserving structural metadata:
    - Isolates chapter title as its own initial chunk for clean chapter pause
    - Detects scene breaks (`***`, `---`, etc.) to trigger dramatic pauses
    - Sanitizes spoken text FIRST, then applies S2.1 expression tags AFTER cleaning
    - Tracks sentence-level original display strings inside each chunk for accurate .srt/.lrc
    """
    if paragraphs_display is None:
        paragraphs_display = list(paragraphs)

    # 1. Pre-process paragraphs and attach scene-break flags
    prepared = []
    for p_raw, p_disp_raw in zip(paragraphs, paragraphs_display):
        if is_scene_break(p_raw) or is_scene_break(p_disp_raw):
            if prepared:
                prepared[-1]["scene_break_after"] = True
            continue

        p_spk = clean_text(p_raw, preserve_s2_tags=False)
        p_disp = clean_display_text(p_disp_raw)
        if not p_spk:
            continue

        if expressions:
            p_spk = inject_expressions(p_spk, intensity=expression_intensity)

        is_title_line = bool(
            len(prepared) == 0
            and re.match(r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Prologue|Epilogue)\b", p_spk, re.I)
            and len(p_spk.split()) <= 25
        )
        sents_disp = split_into_sentences(p_disp) or [p_disp]
        prepared.append({
            "spoken": p_spk,
            "display_sentences": sents_disp,
            "words": len(p_spk.split()),
            "is_title": is_title_line,
            "scene_break_after": False,
        })

    if not prepared:
        return []

    # 2. Group paragraphs into coherent TTS chunks respecting title & scene-break boundaries
    chunks = []
    cur_spk = []
    cur_disp_sents = []
    cur_words = 0

    def _flush(is_title=False, scene_break_after=False):
        nonlocal cur_spk, cur_disp_sents, cur_words
        if cur_spk:
            chunks.append({
                "spoken": _join_spoken_continuously(cur_spk),
                "display": "\n\n".join(cur_disp_sents),
                "sentences_display": list(cur_disp_sents),
                "is_title": is_title,
                "scene_break_after": scene_break_after,
            })
            cur_spk = []
            cur_disp_sents = []
            cur_words = 0

    for item in prepared:
        if item["is_title"]:
            _flush()
            chunks.append({
                "spoken": item["spoken"],
                "display": " ".join(item["display_sentences"]),
                "sentences_display": item["display_sentences"],
                "is_title": True,
                "scene_break_after": item["scene_break_after"],
            })
            continue

        if item["words"] > max_words:
            _flush()
            sents_spk = split_into_sentences(item["spoken"]) or [item["spoken"]]
            sents_disp = item["display_sentences"]

            # Group spoken sentences into sub-chunks <= max_words, then map display sentences proportionally
            spk_groups = []
            tmp_spk = []
            tmp_words = 0
            for s_spk in sents_spk:
                sw = len(s_spk.split())
                if tmp_words + sw <= max_words or not tmp_spk:
                    tmp_spk.append(s_spk)
                    tmp_words += sw
                else:
                    spk_groups.append(tmp_spk)
                    tmp_spk = [s_spk]
                    tmp_words = sw
            if tmp_spk:
                spk_groups.append(tmp_spk)

            disp_cursor = 0
            total_spk_sents = len(sents_spk)
            total_disp_sents = len(sents_disp)
            for g_idx, g_spk in enumerate(spk_groups):
                if total_disp_sents == total_spk_sents:
                    g_disp = sents_disp[disp_cursor : disp_cursor + len(g_spk)]
                    disp_cursor += len(g_spk)
                elif g_idx == len(spk_groups) - 1:
                    g_disp = sents_disp[disp_cursor:]
                else:
                    share = max(1, round((len(g_spk) / max(1, total_spk_sents)) * total_disp_sents))
                    g_disp = sents_disp[disp_cursor : disp_cursor + share]
                    disp_cursor += share
                if not g_disp:
                    g_disp = g_spk
                chunks.append({
                    "spoken": " ".join(g_spk),
                    "display": " ".join(g_disp),
                    "sentences_display": list(g_disp),
                    "is_title": False,
                    "scene_break_after": item["scene_break_after"] if g_idx == len(spk_groups) - 1 else False,
                })
            continue

        if cur_words + item["words"] <= max_words or not cur_spk:
            cur_spk.append(item["spoken"])
            cur_disp_sents.extend(item["display_sentences"])
            cur_words += item["words"]
            if item["scene_break_after"]:
                _flush(scene_break_after=True)
        else:
            _flush()
            cur_spk = [item["spoken"]]
            cur_disp_sents = list(item["display_sentences"])
            cur_words = item["words"]
            if item["scene_break_after"]:
                _flush(scene_break_after=True)

    _flush()

    # Merge short trailing narrative chunks into preceding continuous narrative block so speech flows naturally
    min_words = max(0, int(min_words or 0))
    if min_words > 0 and len(chunks) > 1:
        merged_chunks = [chunks[0]]
        for ch in chunks[1:]:
            prev = merged_chunks[-1]
            ch_wc = len(ch["spoken"].split())
            prev_wc = len(prev["spoken"].split())
            if (
                ch_wc < min_words
                and not prev["is_title"]
                and not ch["is_title"]
                and not prev["scene_break_after"]
                and (prev_wc + ch_wc) <= int(max_words * 1.35)
            ):
                prev["spoken"] = _join_spoken_continuously([prev["spoken"], ch["spoken"]])
                prev["display"] = prev["display"] + "\n\n" + ch["display"]
                prev["sentences_display"].extend(ch["sentences_display"])
                prev["scene_break_after"] = ch["scene_break_after"]
            else:
                merged_chunks.append(ch)
        chunks = merged_chunks

    return chunks


def chunk_text(paragraphs, paragraphs_display=None, max_words=3000, expressions=False, expression_intensity="subtle", min_words=120):
    """
    Backward-compatible chunking wrapper returning `(chunks_spoken, chunks_display)`.
    """
    records = build_chunks_with_metadata(
        paragraphs=paragraphs,
        paragraphs_display=paragraphs_display,
        max_words=max_words,
        expressions=expressions,
        expression_intensity=expression_intensity,
        min_words=min_words,
    )
    return [r["spoken"] for r in records], [r["display"] for r in records]


def parse_comic_info(xml_path):
    """Parses ComicInfo.xml metadata for tagging the final audio file."""
    metadata = {"title": None, "series": None, "writer": None, "number": None}
    if not os.path.exists(xml_path):
        return metadata
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for child in root:
            tag = child.tag.split("}")[-1].lower()
            if tag in metadata:
                metadata[tag] = child.text
    except Exception as e:
        print(f"{WARN} Failed to parse ComicInfo.xml: {e}")
    return metadata


def parse_html_file(html_path):
    """Extracts title and non-duplicated content paragraphs from an HTML file."""
    title = ""
    paragraphs = []
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            content = f.read()

        soup = BeautifulSoup(content, "html.parser")
        for s in soup(["script", "style", "nav", "header", "footer", "iframe", "button", "noscript"]):
            s.decompose()
        for hidden in soup.find_all(attrs={"style": re.compile(r"display:\s*none|visibility:\s*hidden", re.I)}):
            hidden.decompose()

        h1 = soup.find("h1")
        if h1:
            title = h1.get_text().strip()
        else:
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text().strip()

        if title:
            paragraphs.append(title)
        title_norm = _normalize_title_cmp(title)

        p_tags = soup.find_all("p")
        raw_items = [p.get_text().strip() for p in p_tags] if p_tags else [line.strip() for line in soup.get_text().split("\n")]

        body_started = False
        for text in raw_items:
            if not text:
                continue
            if re.search(r"^(?:Author|Translator|TL|PR|Editor|Erdiul)[’']?s?\s*Note\b", text, re.I):
                break
            if re.match(r"^[a-f0-9]{16,64}$", text, re.I):
                continue
            if _BOILERPLATE_LINE_RE.match(text):
                continue
            # Deduplicate repeated chapter header at start of body
            if not body_started and title_norm:
                cand_norm = _normalize_title_cmp(text)
                if cand_norm == title_norm or (
                    len(cand_norm) > 6 and (cand_norm in title_norm or title_norm in cand_norm) and len(text.split()) <= 16
                ):
                    body_started = True
                    continue
            body_started = True
            paragraphs.append(text)
    except Exception as e:
        print(f"{ERR} Error parsing HTML file {html_path}: {e}")

    return title, paragraphs


def parse_txt_file(txt_path):
    """Extracts content paragraphs from a TXT file preserving dialogue, stats, scene breaks, and title."""
    paragraphs = []
    title = os.path.splitext(os.path.basename(txt_path))[0]
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            content = f.read()

        raw_lines = content.split("\n")
        current_para = []

        def is_independent_line(line_str):
            l = line_str.strip()
            if not l:
                return False
            if is_scene_break(l):
                return True
            if l.startswith(("===", "---", "***", "###", "___", "~~~", "==", "--")):
                return True
            if re.match(r"^[A-Za-z\s]{1,25}\s*:\s*.+", l):
                return True
            if re.match(r"^(\d+[\.\)]|[-*•–—]|--[\]>])\s*.+", l):
                return True
            if l.startswith(("[", "{", "【", "『", "「")):
                return True
            return False

        for line in raw_lines:
            line_str = line.strip()
            if not line_str:
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
            elif _BOILERPLATE_LINE_RE.match(line_str):
                if re.search(r"^(?:Author|Translator|TL|PR|Editor|Erdiul)[’']?s?\s*Note\b", line_str, re.I):
                    break
                continue
            elif is_independent_line(line_str):
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
                paragraphs.append(line_str)
            else:
                if current_para and re.search(r"[.!?…\"”’\']$", current_para[-1]):
                    paragraphs.append(" ".join(current_para))
                    current_para = [line_str]
                else:
                    current_para.append(line_str)

        if current_para:
            paragraphs.append(" ".join(current_para))

        # Deduplicate repeated heading on lines 1 & 2 if present
        if len(paragraphs) >= 2:
            n0 = _normalize_title_cmp(paragraphs[0])
            n1 = _normalize_title_cmp(paragraphs[1])
            if n0 and n0 == n1:
                paragraphs.pop(1)
    except Exception as e:
        print(f"{ERR} Error reading TXT file {txt_path}: {e}")

    cleaned = [p.strip() for p in paragraphs if p.strip()]
    if cleaned:
        first = cleaned[0]
        if re.match(r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Prologue|Epilogue)\b", first, re.I) and len(first.split()) <= 20:
            title = first
    return title, cleaned


def extract_input_source(input_path):
    """Handles ZIP/HTML/TXT detection and extraction. Returns (temp_dir, extracted_file, metadata)."""
    temp_dir_obj = None
    extracted_file = None
    metadata = {}

    if not os.path.exists(input_path):
        print(f"{ERR} Input path does not exist: {input_path}")
        sys.exit(1)

    if os.path.isdir(input_path):
        zips = [f for f in os.listdir(input_path) if f.endswith(".zip") and not f.startswith("._")]
        if zips:
            input_path = os.path.join(input_path, zips[0])
        else:
            htmls = [f for f in os.listdir(input_path) if f.endswith((".html", ".htm")) and not f.startswith("._")]
            if htmls:
                input_path = os.path.join(input_path, htmls[0])

    if zipfile.is_zipfile(input_path):
        temp_dir_obj = tempfile.TemporaryDirectory()
        print(f"{INFO} Extracting zip archive: {os.path.basename(input_path)}")
        with zipfile.ZipFile(input_path, "r") as zip_ref:
            zip_ref.extractall(temp_dir_obj.name)

        xml_files, html_files, txt_files = [], [], []
        for root, _, files in os.walk(temp_dir_obj.name):
            for file in files:
                if file.startswith("._"):
                    continue
                path = os.path.join(root, file)
                if file.endswith(".xml"):
                    xml_files.append(path)
                elif file.endswith((".html", ".htm", ".xhtml")):
                    html_files.append(path)
                elif file.endswith(".txt"):
                    txt_files.append(path)

        if xml_files:
            metadata = parse_comic_info(xml_files[0])
        if html_files:
            extracted_file = html_files[0]
        elif txt_files:
            extracted_file = txt_files[0]
        else:
            print(f"{ERR} No HTML or TXT files found inside ZIP archive.")
            sys.exit(1)
    else:
        extracted_file = input_path

    return temp_dir_obj, extracted_file, metadata


def call_tts_api(
    api_key,
    text,
    reference_id,
    model="s2.1-pro-free",
    speed=1.0,
    latency="balanced",
    format="wav",
    bitrate=None,
    temperature=None,
    top_p=None,
    chunk_length=None,
    condition_on_previous_chunks=None,
    include_prosody=False,
    max_retries=5,
):
    """
    Invokes Fish Audio /v1/tts cleanly (matching YouTube-upload defaults unless
    sampling/prosody overrides are explicitly requested), with streaming download,
    audio integrity verification, staged payload fallback, and exponential backoff.
    """
    url = "https://api.fish.audio/v1/tts"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "model": model,
    }

    payload = {
        "text": text,
        "reference_id": reference_id,
        "format": format,
        "speed": speed,
        "normalize": True,
        "latency": latency,
        "temperature": temperature,
        "top_p": top_p,
        "chunk_length": chunk_length,
        "condition_on_previous_chunks": condition_on_previous_chunks,
    }
    if include_prosody or abs(float(speed or 1.0) - 1.0) > 1e-3:
        payload["prosody"] = {"speed": speed, "volume": 0}

    if format == "opus" and bitrate is not None:
        payload["opus_bitrate"] = -1000 if bitrate == -1000 else int(bitrate * 1000 if bitrate < 1000 else bitrate)
    elif format == "mp3" and bitrate is not None:
        payload["mp3_bitrate"] = int(bitrate if bitrate < 1000 else bitrate // 1000)

    payload = {k: v for k, v in payload.items() if v is not None}
    sampling_keys = {"text", "reference_id", "format", "speed", "normalize", "latency", "temperature", "top_p", "chunk_length", "opus_bitrate", "mp3_bitrate"}
    minimal_keys = {"text", "reference_id", "format", "speed", "normalize", "latency", "opus_bitrate", "mp3_bitrate"}
    word_count = len(text.split())

    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=(20, 420), stream=True)
            if response.status_code == 200:
                audio_bytes = b""
                iter_fn = getattr(response, "iter_content", None)
                if callable(iter_fn):
                    parts = [c for c in iter_fn(chunk_size=65536) if isinstance(c, (bytes, bytearray)) and c]
                    if parts:
                        audio_bytes = b"".join(parts)
                if not audio_bytes and isinstance(getattr(response, "content", None), (bytes, bytearray)):
                    audio_bytes = bytes(response.content)
                valid, reason, _ = validate_audio_bytes(audio_bytes, format, word_count=word_count)
                if valid:
                    return audio_bytes
                print(f"{WARN} Corrupt/empty TTS response on attempt {attempt}/{max_retries}: {reason}")
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise Exception(f"Invalid TTS audio returned: {reason}")

            try:
                err_data = response.json()
                err_msg = err_data.get("message") or err_data.get("detail") or response.text
            except Exception:
                err_msg = response.text

            print(f"{WARN} API Error {response.status_code} on attempt {attempt}/{max_retries}: {err_msg}")

            # Automatic schema fallback: strip optional wrapper fields first, preserving temperature/top_p
            if response.status_code in (400, 422):
                if any(k not in sampling_keys for k in payload):
                    print(f"{INFO} Retrying TTS without prosody wrapper fields...")
                    payload = {k: v for k, v in payload.items() if k in sampling_keys}
                    continue
                if any(k not in minimal_keys for k in payload):
                    print(f"{INFO} Retrying with minimal compatible TTS payload...")
                    payload = {k: v for k, v in payload.items() if k in minimal_keys}
                    continue

            if response.status_code in [429, 500, 502, 503, 504]:
                print(f"{INFO} Retrying in {delay:.1f}s...")
                time.sleep(delay)
                delay *= 2
                continue

            raise Exception(f"Fatal API Error {response.status_code}: {err_msg}")
        except requests.RequestException as e:
            print(f"{WARN} Network error on attempt {attempt}/{max_retries}: {e}")
            if attempt == max_retries:
                raise e
            time.sleep(delay)
            delay *= 2

    raise Exception(f"Failed to generate speech after {max_retries} attempts.")


def get_text_hash(text: str) -> str:
    """Generates sha256 checksum for the text chunk."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_ffmpeg() -> bool:
    """Validates if FFmpeg is installed and accessible."""
    return shutil.which("ffmpeg") is not None


def main():
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Advanced Audio-Only Novel-to-Audiobook Generator using Fish Audio S2.1 + Studio Mastering.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", help="Path to ZIP, HTML, or TXT file. Auto-detects in current dir if omitted.")
    parser.add_argument("-o", "--output", help="Output audio file path.")
    parser.add_argument("-f", "--format", default=cfg.get("format", "opus"), choices=["mp3", "opus", "wav"], help="Output audio format.")
    parser.add_argument("-b", "--bitrate", type=int, help="Output bitrate (default: 64 for opus, 192 for mp3).")
    default_api_key = os.environ.get("FISH_AUDIO_API_KEY") or os.environ.get("FISH_API_KEY") or cfg.get("api_key", "")
    parser.add_argument("-k", "--api-key", default=default_api_key, help="Fish Audio API Key.")
    parser.add_argument("-v", "--voice-id", default=cfg.get("voice_id", "fb4f1d2e535b4cfd89bb9e0d169f4e9f"), help="Fish Audio Reference Voice ID.")
    parser.add_argument("-m", "--model", default=cfg.get("model", "s2.1-pro-free"), help="Fish Audio TTS Model.")
    parser.add_argument("-s", "--speed", type=float, default=float(cfg.get("speed", 1.0)), help="Speech speed multiplier.")
    parser.add_argument("-l", "--latency", default=cfg.get("latency", "balanced"), choices=["normal", "balanced", "low"], help="Latency selection.")
    parser.add_argument("-w", "--max-words", type=int, default=int(cfg.get("max_words_per_chunk", 3000)), help="Maximum words per TTS request chunk.")
    parser.add_argument("--min-words", type=int, default=int(cfg.get("min_words_per_chunk", 120)), help="Minimum words before merging short trailing paragraphs.")
    parser.add_argument("-e", "--expressions", action="store_true", default=bool(cfg.get("expressions", False)), help="Enable Fish Audio S2.1 inline [emotion] expression tags.")
    parser.add_argument("--no-expressions", action="store_false", dest="expressions", help="Disable inline emotional expression tags.")
    parser.add_argument("--expression-intensity", default=cfg.get("expression_intensity", "subtle"), choices=["off", "subtle", "balanced"], help="Emotion tagging density.")
    parser.add_argument("--temperature", type=float, default=cfg.get("temperature"), help="Optional Fish Audio sampling temperature (None = native API default).")
    parser.add_argument("--top-p", type=float, default=cfg.get("top_p"), help="Optional Fish Audio nucleus sampling top_p (None = native API default).")
    parser.add_argument("--chunk-length", type=int, default=cfg.get("chunk_length"), help="Optional Fish Audio internal chunk_length (None = native API default).")
    parser.add_argument("--master", action="store_true", dest="master_audio", default=bool(cfg.get("master_audio", True)), help="Assemble lossless WAV chunks with structural pauses and single-pass encode.")
    parser.add_argument("--no-master", action="store_false", dest="master_audio", help="Skip WAV assembly and merge direct TTS chunks.")
    parser.add_argument("--trim-silence", action="store_true", dest="trim_silence", default=bool(cfg.get("trim_silence", False)), help="Trim leading digital silence (-72dB) on chunk edges.")
    parser.add_argument("--no-trim-silence", action="store_false", dest="trim_silence", help="Preserve natural leading/trailing pauses verbatim.")
    parser.add_argument("--loudnorm", action="store_true", dest="loudnorm", default=bool(cfg.get("apply_loudnorm", False)), help="Apply two-pass EBU R128 loudness normalization.")
    parser.add_argument("--no-loudnorm", action="store_false", dest="loudnorm", help="Bypass EBU R128 loudnorm compression to preserve original voice dynamics.")
    parser.add_argument("--target-lufs", type=float, default=float(cfg.get("target_lufs", -18.0)), help="EBU R128 integrated loudness target (LUFS) when --loudnorm is enabled.")
    parser.add_argument("--ambient", default=cfg.get("ambient_audio", "none"), choices=["none", "rain"], help="Optional ambient background audio.")
    parser.add_argument("--ambient-volume", type=float, default=float(cfg.get("ambient_volume", 0.0)), help="Ambient background volume (0.0 - 0.3).")
    parser.add_argument("--align", default=cfg.get("subtitle_alignment", "cadence"), choices=["cadence", "whisper"], help="Subtitle timestamp alignment mode.")
    parser.add_argument("-t", "--threads", type=int, default=int(cfg.get("threads", 8)), help="Parallel TTS worker threads.")
    parser.add_argument("--keep-cache", action="store_true", help="Keep intermediate chunk cache files after merging.")

    args = parser.parse_args()

    if args.bitrate is None:
        args.bitrate = 64 if args.format == "opus" else (192 if args.format == "mp3" else 0)

    print(f"\n{Color.BOLD}{Color.PURPLE}============================================================{Color.END}")
    print(f"{Color.BOLD}{Color.CYAN}     🎙️ FISH AUDIO S2.1 STUDIO AUDIOBOOK GENERATOR 🎙️{Color.END}")
    print(f"{Color.BOLD}{Color.PURPLE}============================================================{Color.END}")

    if not check_ffmpeg():
        print(f"{ERR} FFmpeg was not found! Please install ffmpeg first.")
        sys.exit(1)

    if not args.api_key:
        print(f"{ERR} FISH_AUDIO_API_KEY is required (set env FISH_AUDIO_API_KEY or pass -k).")
        sys.exit(1)

    if not args.input:
        zip_files, html_files, txt_files = [], [], []
        try:
            for entry in os.scandir("."):
                if entry.is_file() and not entry.name.startswith("._"):
                    if entry.name.endswith(".zip"):
                        zip_files.append(entry.path)
                    elif entry.name.endswith((".html", ".htm")):
                        html_files.append(entry.path)
                    elif entry.name.endswith(".txt"):
                        txt_files.append(entry.path)
                elif entry.is_dir() and not entry.name.startswith("."):
                    for sub_entry in os.scandir(entry.path):
                        if sub_entry.is_file() and not sub_entry.name.startswith("._"):
                            if sub_entry.name.endswith(".zip"):
                                zip_files.append(sub_entry.path)
                            elif sub_entry.name.endswith((".html", ".htm")):
                                html_files.append(sub_entry.path)
                            elif sub_entry.name.endswith(".txt"):
                                txt_files.append(sub_entry.path)
        except Exception as e:
            print(f"Warning scanning dir: {e}")

        if zip_files:
            args.input = zip_files[0]
        elif html_files:
            args.input = html_files[0]
        elif txt_files:
            args.input = txt_files[0]
        else:
            print(f"{ERR} No input file specified and none found.")
            sys.exit(1)

    temp_dir_obj, extracted_file, xml_metadata = extract_input_source(args.input)

    if extracted_file.endswith((".html", ".htm", ".xhtml")):
        file_title, paragraphs = parse_html_file(extracted_file)
    else:
        file_title, paragraphs = parse_txt_file(extracted_file)

    paragraphs_display = list(paragraphs)
    meta_title = xml_metadata.get("title") or file_title or "Unknown Title"
    meta_series = xml_metadata.get("series") or "Audiobook"
    meta_writer = xml_metadata.get("writer") or "Unknown Writer"
    meta_number = xml_metadata.get("number") or "1"

    if meta_writer == "Unknown Writer" and meta_series and meta_series != "Audiobook":
        try:
            from novel_info_manager import get_novel_info
            resolved_info = get_novel_info(meta_series)
            if resolved_info and resolved_info.get("author"):
                meta_writer = resolved_info["author"]
        except Exception:
            pass

    # Prepend clean chapter title to TXT files if missing from paragraph 0
    if paragraphs and not re.match(r"^(?:Volume\s*\d+\s*[-_ :]+)?(?:Chapter|Episode|Prologue|Epilogue)\b", paragraphs[0], re.I):
        if meta_title and meta_title != "Unknown Title":
            paragraphs.insert(0, meta_title)
            paragraphs_display.insert(0, meta_title)

    if not args.output:
        clean_series = sanitize_filename_component(meta_series)
        clean_title = sanitize_filename_component(meta_title)
        args.output = f"{clean_series} - {clean_title}.{args.format}" if (clean_series and clean_series != "Audiobook") else f"{clean_title}.{args.format}"

    output_path = os.path.abspath(args.output)
    output_dir = os.path.dirname(output_path)
    output_basename = os.path.splitext(os.path.basename(output_path))[0]
    cache_dir = os.path.join(output_dir, f"{output_basename}_cache")
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "state.json")

    chunk_records = build_chunks_with_metadata(
        paragraphs=paragraphs,
        paragraphs_display=paragraphs_display,
        max_words=args.max_words,
        expressions=args.expressions,
        expression_intensity=args.expression_intensity,
        min_words=args.min_words,
    )
    chunks = [r["spoken"] for r in chunk_records]
    total_words = sum(len(c.split()) for c in chunks)
    est_min = int(total_words / 150)
    est_sec = int((total_words / 150 - est_min) * 60)

    tts_format = cfg.get("tts_format", "wav") if args.master_audio else args.format
    tts_bitrate = None if tts_format == "wav" else args.bitrate
    opus_application = cfg.get("opus_application", "audio")
    sample_rate = int(cfg.get("sample_rate", 48000))

    print(f"\n{Color.BOLD}📖 Book Metadata:{Color.END}")
    print(f"  • Series:    {meta_series}")
    print(f"  • Chapter:   {meta_title}")
    print(f"  • Author:    {meta_writer}")
    print(f"  • Chunks:    {len(chunks)} ({total_words} words, ~{est_min}m {est_sec}s)")
    master_desc = (
        f"Enabled (WAV -> {'2-Pass ' + str(args.target_lufs) + ' LUFS' if args.loudnorm else 'Pure Uncompressed'} -> {args.format.upper()})"
        if args.master_audio
        else f"Disabled (Direct {args.format.upper()})"
    )
    print(f"  • Mastering: {master_desc}")
    print(f"  • S2.1 Tags: {'Enabled (' + args.expression_intensity + ')' if args.expressions else 'Disabled'}")
    print(f"  • Subtitles: {args.align.upper()} alignment (sentence-level)")
    print("============================================================")

    condition_prev_opt = cfg.get("condition_on_previous_chunks")
    cached_chunks = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                state = json.load(f)
                if (
                    state.get("reference_id") == args.voice_id
                    and state.get("model") == args.model
                    and state.get("speed") == args.speed
                    and state.get("tts_format") == tts_format
                    and state.get("temperature") == args.temperature
                    and state.get("top_p") == args.top_p
                    and state.get("chunk_length") == args.chunk_length
                    and state.get("condition_on_previous_chunks") == condition_prev_opt
                ):
                    cached_chunks = state.get("chunks", {})
                else:
                    print(f"{WARN} Voice/synthesis settings changed. Invalidating chunk cache...")
        except Exception as e:
            print(f"{WARN} Cache state unreadable: {e}")

    manifest_lock = threading.Lock()
    print_lock = threading.Lock()
    chunk_filenames = [f"chunk_{i:03d}.{tts_format}" for i in range(len(chunks))]

    def process_chunk(idx, chunk_content):
        chunk_filename = chunk_filenames[idx]
        chunk_path = os.path.join(cache_dir, chunk_filename)
        current_hash = get_text_hash(chunk_content)
        chunk_wc = len(chunk_content.split())

        cache_valid = False
        with manifest_lock:
            c_info = cached_chunks.get(str(idx))
            if c_info and c_info.get("text_hash") == current_hash and os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 64:
                cache_valid = True

        if cache_valid:
            with print_lock:
                print(f"{SKIP} Chunk {idx + 1:03d}/{len(chunks):03d} cached ({chunk_wc} words)")
            return chunk_filename

        with print_lock:
            print(f"{TTS} Generating chunk {idx + 1:03d}/{len(chunks):03d} ({chunk_wc} words)...")

        audio_data = call_tts_api(
            api_key=args.api_key,
            text=chunk_content,
            reference_id=args.voice_id,
            model=args.model,
            speed=args.speed,
            latency=args.latency,
            format=tts_format,
            bitrate=tts_bitrate,
            temperature=args.temperature,
            top_p=args.top_p,
            chunk_length=args.chunk_length,
            condition_on_previous_chunks=condition_prev_opt,
        )

        with open(chunk_path, "wb") as f:
            f.write(audio_data)

        with manifest_lock:
            cached_chunks[str(idx)] = {
                "text_hash": current_hash,
                "word_count": chunk_wc,
                "filename": chunk_filename,
            }
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "reference_id": args.voice_id,
                        "model": args.model,
                        "speed": args.speed,
                        "tts_format": tts_format,
                        "temperature": args.temperature,
                        "top_p": args.top_p,
                        "chunk_length": args.chunk_length,
                        "condition_on_previous_chunks": condition_prev_opt,
                        "chunks": cached_chunks,
                    },
                    f,
                    indent=2,
                )

        with print_lock:
            print(f"{OK} Chunk {idx + 1:03d}/{len(chunks):03d} complete!")
        return chunk_filename

    completed_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(process_chunk, idx, content): idx for idx, content in enumerate(chunks)}
        for future in concurrent.futures.as_completed(futures):
            completed_count += 1
            try:
                future.result()
                try:
                    from telegram_tracker import notify_progress
                    pct = int((completed_count / max(1, len(chunks))) * 50)
                    notify_progress(
                        1,
                        "TTS Voice Synthesis",
                        pct,
                        f"Synthesized chunk {completed_count}/{len(chunks)} ({int(completed_count / len(chunks) * 100)}%)",
                        novel=meta_series,
                        chapters=meta_title,
                    )
                except Exception:
                    pass
            except Exception as e:
                print(f"{ERR} Synthesis aborted due to error: {e}")
                sys.exit(1)

    print(f"\n{Color.BOLD}▶ Mastering & assembling chapter audio...{Color.END}")
    input_dir = temp_dir_obj.name if temp_dir_obj else (os.path.dirname(os.path.abspath(args.input)) if args.input else None)
    cover_ext = str(cfg.get("cover_format", "webp")).lower().lstrip(".")
    if cover_ext not in ("webp", "jpg", "jpeg", "png"):
        cover_ext = "webp"
    cover_out_path = os.path.join(output_dir, f"{output_basename}_cover.{cover_ext}")
    cover_generated = generate_cover_image(
        series_title=meta_series,
        chapter_title=meta_title,
        chapter_number=meta_number,
        author=meta_writer,
        output_jpg_path=cover_out_path,
        cache_dir=cache_dir,
        input_dir=input_dir,
    )

    chunk_items = [
        {
            "path": os.path.join(cache_dir, fname),
            "is_title": rec["is_title"],
            "scene_break_after": rec["scene_break_after"],
        }
        for fname, rec in zip(chunk_filenames, chunk_records)
    ]

    base_meta = {
        "title": meta_title,
        "album": meta_series,
        "artist": meta_writer,
        "track": str(meta_number),
    }

    if args.master_audio:
        chunk_timings = assemble_and_master_chapter(
            chunk_items=chunk_items,
            cache_dir=cache_dir,
            output_path=output_path,
            audio_format=args.format,
            bitrate=args.bitrate,
            opus_application=opus_application,
            master_audio=True,
            trim_silence=args.trim_silence,
            apply_loudnorm=args.loudnorm,
            target_lufs=args.target_lufs,
            target_tp=float(cfg.get("target_tp", -1.5)),
            target_lra=float(cfg.get("target_lra", 14.0)),
            sample_rate=sample_rate,
            title_pause_sec=float(cfg.get("title_pause_sec", 0.55)),
            paragraph_pause_sec=float(cfg.get("paragraph_pause_sec", 0.38)),
            scene_pause_sec=float(cfg.get("scene_pause_sec", 0.85)),
            chunk_crossfade_ms=float(cfg.get("chunk_crossfade_ms", 0.0)),
            normalize_chunk_rms=bool(cfg.get("normalize_chunk_rms", True)),
            ambient_audio=args.ambient,
            ambient_volume=args.ambient_volume,
            metadata=base_meta,
        )
    else:
        # Unmastered fallback concat
        concat_list = os.path.join(cache_dir, "concat_list.txt")
        with open(concat_list, "w", encoding="utf-8") as cf:
            for item in chunk_items:
                escaped = os.path.abspath(item["path"]).replace("'", "'\\''")
                cf.write(f"file '{escaped}'\n")
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-f", "concat", "-safe", "0", "-i", concat_list, "-c", "copy", output_path],
            check=True,
        )
        chunk_timings = []
        cursor = 0.0
        for item in chunk_items:
            d = get_audio_duration(item["path"]) or 0.0
            chunk_timings.append((cursor, cursor + d))
            cursor += d

    # Build sentence-level synchronized subtitles (+ optional Whisper forced alignment)
    subtitles_out_path = os.path.join(output_dir, f"{output_basename}_subtitles.json")
    subtitles_data = build_sentence_subtitles([r["sentences_display"] for r in chunk_records], chunk_timings)
    if args.align == "whisper":
        subtitles_data = align_subtitles_with_whisper(
            output_path,
            subtitles_data,
            model_name=cfg.get("whisper_model", "tiny"),
        )

    with open(subtitles_out_path, "w", encoding="utf-8") as sf:
        json.dump(subtitles_data, sf, indent=2, ensure_ascii=False)
    print(f"{OK} Generated sentence-level subtitles ({len(subtitles_data)} lines): {os.path.basename(subtitles_out_path)}")

    srt_file = os.path.splitext(subtitles_out_path)[0] + ".srt"
    lrc_file = os.path.splitext(subtitles_out_path)[0] + ".lrc"
    generate_srt_from_subtitles(subtitles_data, srt_file)
    lrc_text = generate_lrc_from_subtitles(subtitles_data, lrc_file)
    raw_transcript = "\n".join([item.get("text", "") for item in subtitles_data if item.get("text")])

    # Embed chapter marker FIRST, then cover art + synced LRC + transcript LAST
    total_dur = get_audio_duration(output_path) or (chunk_timings[-1][1] if chunk_timings else 0.0)
    try:
        ch_num_int = int(re.findall(r"\d+", str(meta_number))[0]) if re.findall(r"\d+", str(meta_number)) else 1
    except Exception:
        ch_num_int = 1
    embed_chapters_into_audio(
        audio_path=output_path,
        chapters_timeline=[{"number": ch_num_int, "title": meta_title, "start": 0.0, "end": total_dur}],
        series_title=meta_series,
        compilation_title=meta_title,
        author=meta_writer,
    )
    embed_cover_in_audio(
        audio_path=output_path,
        cover_path=cover_out_path if cover_generated else None,
        title=meta_title,
        artist=meta_writer if meta_writer != "Unknown Writer" else meta_series,
        album=meta_series,
        track=str(meta_number),
        subtitles_text=raw_transcript[:65000] if raw_transcript else "",
        lyrics_lrc=lrc_text[:65000] if lrc_text else "",
    )

    if not args.keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    if temp_dir_obj:
        temp_dir_obj.cleanup()

    print(f"\n{Color.BOLD}{Color.GREEN}✨ ALL DONE! Mastered audiobook ready: {output_path} ✨{Color.END}\n")


if __name__ == "__main__":
    main()
