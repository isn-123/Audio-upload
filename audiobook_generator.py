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

    # 11. Normalize spaces around punctuation (preserve "..." spacing cleanly)
    text = re.sub(r"\s+([.,!?:;])", r"\1", text)
    text = re.sub(r"(\.\.\.)(?=[A-Za-z0-9\"“‘'])", r"\1 ", text)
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


def extract_episode_subtitle(chapter_title: str) -> str:
    """Extracts the descriptive subtitle from a chapter heading (e.g. 'Chapter 1: Foo' -> 'Foo')."""
    if not chapter_title:
        return ""
    stripped = re.sub(
        r"^(?:Vol(?:ume)?\.?\s*\d+\s*[-_:|–—]*\s*)?(?:Chapter|Ch\.?|Episode|Ep\.?|Part|Pt\.?)\s*\d+(?:\s*[-–]\s*\d+)?(?:\.\d+)?(?:\s*[-_:|–—]+\s*)?",
        "",
        str(chapter_title).strip(),
        flags=re.IGNORECASE,
    ).strip()
    if not stripped or stripped.lower() in {"audiobook", "unknown title"}:
        return ""
    return stripped


def wrap_text_lines(text: str, measure_width_fn, max_width: int, max_lines: int = 3) -> tuple:
    """
    Word-wraps text to fit within `max_width` pixels using `measure_width_fn(line) -> float`.
    Returns `(lines, fits_all)` where `fits_all` is True iff all words fit within `max_lines`.
    """
    words = str(text or "").split()
    if not words:
        return ([""], True)

    lines = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if measure_width_fn(candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)

    fits_all = len(lines) <= max_lines and all(measure_width_fn(ln) <= max_width for ln in lines)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        last = lines[-1]
        while last and measure_width_fn(f"{last}...") > max_width:
            if " " in last:
                last = last.rsplit(" ", 1)[0]
            else:
                last = last[:-1]
        lines[-1] = f"{last}..." if last else "..."
    return (lines, fits_all)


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
    """Generates a 1280x720 stylized audiobook cover image for embedding and previews."""
    try:
        from PIL import Image, ImageDraw, ImageFilter, ImageFont

        base_poster_path = None
        vol_num = None

        is_tensura = bool(series_title and ("tensura" in series_title.lower() or "slime" in series_title.lower()))
        if is_tensura:
            text_to_search = f"{chapter_title} {chapter_number} {input_dir or ''}"
            vol_match = re.search(r"Vol(?:ume)?\.?\s*(\d+)", text_to_search, re.I)
            if vol_match:
                vol_num = vol_match.group(1)
            else:
                try:
                    ch_n = int(str(chapter_number).split("-")[0].strip())
                    vol_ranges = [
                        (1, 8, "12"), (9, 16, "13"), (17, 25, "14"), (26, 33, "15"),
                        (34, 40, "16"), (41, 45, "17"), (46, 53, "18"), (54, 61, "19"),
                        (62, 68, "20"), (69, 76, "21"), (77, 81, "22"), (82, 89, "23"),
                    ]
                    for lo, hi, v in vol_ranges:
                        if lo <= ch_n <= hi:
                            vol_num = v
                            break
                except Exception:
                    pass

            if vol_num:
                cand = os.path.abspath(f"./novel/Tensura_Vol{vol_num}_cover.jpg")
                if os.path.exists(cand):
                    base_poster_path = cand

            if not base_poster_path and input_dir and os.path.abspath(input_dir) != os.path.abspath("./novel"):
                for name in ["cover.jpg", "cover.png", "cover.jpeg"]:
                    p = os.path.join(input_dir, name)
                    if os.path.exists(p):
                        base_poster_path = p
                        break

            if not base_poster_path:
                cand = os.path.abspath("./novel/Tensura_cover.jpg")
                base_poster_path = cand if os.path.exists(cand) else os.path.abspath("./novel/Tensura_Vol12_cover.jpg")

        if not base_poster_path:
            candidate_names = []
            if series_title:
                clean_title = re.sub(r"[^\w\s-]", "", series_title).strip()
                candidate_names.extend([
                    f"{series_title}_cover.jpg",
                    f"{series_title}_cover.png",
                    f"{series_title}_cover.jpeg",
                    f"{clean_title}_cover.jpg",
                    f"{clean_title}_cover.png",
                    f"{series_title}.jpg",
                    f"{series_title}.png",
                ])
            candidate_names.extend(["cover.jpg", "cover.png", "poster.jpg", "poster.png", "cover.jpeg", "poster.jpeg"])

            dirs_to_check = [os.path.abspath("./novel")]
            if input_dir:
                dirs_to_check.append(input_dir)
            dirs_to_check.append(os.getcwd())

            for d in dirs_to_check:
                for name in candidate_names:
                    path = os.path.join(d, name)
                    if os.path.exists(path):
                        base_poster_path = path
                        break
                if base_poster_path:
                    break

        if not base_poster_path and input_dir and os.path.exists(input_dir):
            try:
                for fname in os.listdir(input_dir):
                    if fname.lower().endswith((".jpg", ".jpeg", ".png")) and not fname.startswith("._"):
                        if "_cover.jpg" not in fname and "preview_cover" not in fname:
                            base_poster_path = os.path.join(input_dir, fname)
                            break
            except Exception:
                pass

        if not base_poster_path:
            print(f"[i] Attempting GDrive/online cover fetch for: {series_title}...")
            try:
                from novel_info_manager import ensure_novel_assets
                assets = ensure_novel_assets(series_title, target_dir=os.path.abspath("./novel"))
                base_poster_path = assets.get("cover")
            except Exception as e:
                print(f"[!] Note: Remote GDrive asset fetch failed: {e}")
            if not base_poster_path:
                base_poster_path = download_novel_poster(series_title, cache_dir)

        canvas_w, canvas_h = 1280, 720
        img = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))
        draw = ImageDraw.Draw(img)

        def get_font(name, size):
            script_dir = os.path.dirname(os.path.abspath(__file__))
            paths = [
                os.path.join(script_dir, "fonts", f"{name}.ttf"),
                os.path.join(script_dir, "fonts", f"{name}.otf"),
                os.path.join(".", "fonts", f"{name}.ttf"),
                os.path.join(".", "fonts", f"{name}.otf"),
                f"/usr/share/fonts/truetype/dejavu/{name}.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                os.path.join(script_dir, "fonts", "DejaVuSans.ttf"),
                os.path.join(".", "fonts", "DejaVuSans.ttf"),
            ]
            for p in paths:
                if os.path.exists(p):
                    try:
                        return ImageFont.truetype(p, size)
                    except Exception:
                        pass
            return ImageFont.load_default()

        font_number = get_font("DejaVuSerif", 140)

        if base_poster_path and os.path.exists(base_poster_path):
            poster = Image.open(base_poster_path).convert("RGB")
            pw, ph = poster.size

            thumb_bg_path = None
            bg_candidates = [
                os.path.join(cache_dir, f"{series_title}_thumb_bg.png") if series_title else None,
                os.path.join(cache_dir, f"{series_title}_thumb_bg.jpg") if series_title else None,
                f"./novel/{series_title}_thumb_bg.png" if series_title else None,
                f"./novel/{series_title}_thumb_bg.jpg" if series_title else None,
                os.path.join(input_dir, f"{series_title}_thumb_bg.png") if (input_dir and series_title) else None,
                os.path.join(input_dir, f"{series_title}_thumb_bg.jpg") if (input_dir and series_title) else None,
                os.path.join(cache_dir, "thumb_bg.png"),
                os.path.join(cache_dir, "thumb_bg.jpg"),
            ]
            if series_title and "reverend" in series_title.lower():
                bg_candidates.extend(["./novel/thumb_bg.png", "./novel/thumb_bg.jpg"])

            for cand in bg_candidates:
                if cand and os.path.exists(cand):
                    thumb_bg_path = cand
                    break

            if not thumb_bg_path and series_title:
                try:
                    from novel_info_manager import ensure_novel_assets
                    assets = ensure_novel_assets(series_title, target_dir=os.path.abspath("./novel"))
                    if assets.get("thumb_bg") and os.path.exists(assets["thumb_bg"]):
                        thumb_bg_path = assets["thumb_bg"]
                except Exception:
                    pass

            script_dir = os.path.dirname(os.path.abspath(__file__))
            skynight_candidates = [
                os.path.join(script_dir, "Skynight.otf"),
                "./Skynight.otf",
                os.path.join(script_dir, "fonts", "DejaVuSans-Bold.ttf"),
                "./fonts/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
            font_skynight_path = next((p for p in skynight_candidates if os.path.exists(p)), "./Skynight.otf")

            def pick_font_path(candidates):
                script_dir = os.path.dirname(os.path.abspath(__file__))
                for name in candidates:
                    for p in [
                        os.path.join(script_dir, "fonts", name),
                        os.path.join(".", "fonts", name),
                        os.path.join(script_dir, name),
                        os.path.join(".", name),
                        f"/usr/share/fonts/truetype/dejavu/{name}",
                    ]:
                        if os.path.exists(p):
                            return p
                return None

            font_display_path = pick_font_path([
                "CinzelDecorative-Bold.ttf", "Cinzel.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSans-Bold.ttf",
            ])
            font_serif_path = pick_font_path([
                "Cinzel.ttf", "Marcellus-Regular.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSans-Bold.ttf",
            ])
            font_sub_path = pick_font_path([
                "Marcellus-Regular.ttf", "Cinzel.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf",
            ])
            font_fallback_path = pick_font_path([
                "DejaVuSans-Bold.ttf", "DejaVuSans.ttf",
            ])

            def load_ttf(path, size):
                if path:
                    try:
                        return ImageFont.truetype(path, size)
                    except Exception:
                        pass
                return ImageFont.load_default()

            if thumb_bg_path:
                custom_bg = Image.open(thumb_bg_path).convert("RGB")
                bg = custom_bg.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                overlay = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                o_draw = ImageDraw.Draw(overlay)
                # Keep left hero artwork & embedded series logo (x < 680) untouched;
                # build a clean dark frosted panel gradient strictly on the right side.
                for x in range(590, canvas_w):
                    factor = min(1.0, (x - 590) / 185.0)
                    alpha = int(218 * (factor ** 1.35))
                    o_draw.line([(x, 0), (x, canvas_h)], fill=(7, 9, 15, alpha))
                badge_mask = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
                bm_draw = ImageDraw.Draw(badge_mask)
                bm_draw.ellipse([(720, 60), (1250, 660)], fill=(5, 7, 13, 145))
                badge_mask = badge_mask.filter(ImageFilter.GaussianBlur(45))
                overlay = Image.alpha_composite(overlay, badge_mask)
                img = Image.alpha_composite(bg.convert("RGBA"), overlay).convert("RGB")
                draw = ImageDraw.Draw(img)
                badge_start_x = 740
                badge_end_x = canvas_w - 45
                badge_center_x = (badge_start_x + badge_end_x) // 2
            else:
                bg = poster.resize((canvas_w, canvas_h), Image.Resampling.LANCZOS)
                bg = bg.filter(ImageFilter.GaussianBlur(radius=25))
                dark_overlay = Image.new("RGBA", (canvas_w, canvas_h), (12, 13, 19, 195))
                bg.paste(dark_overlay, (0, 0), dark_overlay)
                img = bg
                draw = ImageDraw.Draw(img)

                new_h = 656
                new_w = int(pw * (new_h / ph))
                fg_poster = poster.resize((new_w, new_h), Image.Resampling.LANCZOS)
                fg_x, fg_y = 42, 32
                shadow = Image.new("RGBA", (new_w + 28, new_h + 28), (0, 0, 0, 190)).filter(ImageFilter.GaussianBlur(12))
                img.paste(shadow, (fg_x - 10, fg_y - 4), shadow)
                img.paste(fg_poster, (fg_x, fg_y))
                draw.rectangle([(fg_x, fg_y), (fg_x + new_w, fg_y + new_h)], outline=(212, 175, 55), width=3)
                badge_start_x = fg_x + new_w + 48
                badge_end_x = canvas_w - 45
                badge_center_x = (badge_start_x + badge_end_x) // 2

            panel_w = badge_end_x - badge_start_x
            gold_main = (222, 186, 88)
            gold_dim = (176, 144, 66)

            if is_tensura and vol_num:
                badge_header = "VOLUME"
                badge_main_number = str(vol_num)
                title_block_text = "THAT TIME I GOT REINCARNATED AS A SLIME"
                if part_num and total_parts:
                    badge_tag = f"PART {part_num} OF {total_parts}  •  AUDIOBOOK"
                elif part_num:
                    badge_tag = f"PART {part_num}  •  AUDIOBOOK"
                else:
                    badge_tag = "UNABRIDGED AUDIOBOOK"
            else:
                badge_header = "CHAPTER"
                badge_main_number = str(chapter_number)
                title_block_text = (series_title or "Audiobook").strip().upper()
                ep_sub = extract_episode_subtitle(chapter_title)
                if part_num and total_parts:
                    badge_tag = f"PART {part_num} OF {total_parts}  •  AUDIOBOOK"
                elif part_num:
                    badge_tag = f"PART {part_num}  •  AUDIOBOOK"
                elif ep_sub:
                    badge_tag = ep_sub.upper()
                else:
                    badge_tag = "UNABRIDGED AUDIOBOOK"

            def _measure_w(txt, fnt):
                if not txt:
                    return 0
                bb = draw.textbbox((0, 0), txt, font=fnt)
                return max(0, bb[2] - bb[0])

            def _draw_centered_glyphs(cy, txt, fnt, fallback_fnt, fill, shadow_offset=0):
                # Compute exact total width across glyph fallbacks so centering is pixel-accurate
                glyphs = []
                total_w = 0
                for ch in str(txt):
                    used = fnt
                    if not ch.isspace() and fallback_fnt:
                        try:
                            if fnt.getmask(ch).size[1] == 0 and fallback_fnt.getmask(ch).size[1] > 0:
                                used = fallback_fnt
                        except Exception:
                            pass
                    bb = draw.textbbox((0, 0), ch, font=used)
                    cw = max(0, bb[2] - bb[0])
                    if cw == 0 and ch.isspace():
                        cw = max(8, getattr(used, "size", 24) // 3)
                    glyphs.append((ch, used, cw))
                    total_w += cw

                cx = badge_center_x - (total_w // 2)
                if shadow_offset:
                    sx = cx + shadow_offset
                    for ch, used, cw in glyphs:
                        draw.text((sx, cy + shadow_offset), ch, font=used, fill=(0, 0, 0))
                        sx += cw
                for ch, used, cw in glyphs:
                    draw.text((cx, cy), ch, font=used, fill=fill)
                    cx += cw

            # 1. Eyebrow Header with subtle editorial flanking hairlines
            font_header = load_ttf(font_serif_path, 34)
            hdr_w = _measure_w(badge_header, font_header)
            hdr_h = draw.textbbox((0, 0), badge_header, font=font_header)[3]
            hdr_y = 92
            hdr_mid_y = hdr_y + (hdr_h // 2) + 4
            wing = min(56, max(18, (panel_w - hdr_w - 36) // 2))
            if wing >= 16:
                hx1 = badge_center_x - (hdr_w // 2) - 16
                hx2 = badge_center_x + (hdr_w // 2) + 16
                draw.line([(hx1 - wing, hdr_mid_y), (hx1, hdr_mid_y)], fill=gold_dim, width=2)
                draw.line([(hx2, hdr_mid_y), (hx2 + wing, hdr_mid_y)], fill=gold_dim, width=2)
            _draw_centered_glyphs(hdr_y, badge_header, font_header, load_ttf(font_fallback_path, 34), gold_main, shadow_offset=2)

            # 2. Hero Chapter / Volume Number
            num_str = str(badge_main_number)
            max_num_w = panel_w - 24
            num_font_size = 188 if len(num_str) <= 3 else (152 if len(num_str) <= 6 else 116)
            font_num = load_ttf(font_display_path, num_font_size)
            while _measure_w(num_str, font_num) > max_num_w and num_font_size > 46:
                num_font_size -= 4
                font_num = load_ttf(font_display_path, num_font_size)
            num_bb = draw.textbbox((0, 0), num_str, font=font_num)
            num_w = num_bb[2] - num_bb[0]
            num_h = num_bb[3] - num_bb[1]
            num_y = max(148, 250 - (num_h // 2))
            _draw_centered_glyphs(
                num_y,
                num_str,
                font_num,
                load_ttf(font_fallback_path, num_font_size),
                (248, 249, 252),
                shadow_offset=4,
            )

            # 3. Ornamental Gold Rule + Diamond Centerpiece
            rule_y = max(368, num_y + num_h + 34)
            rule_half = max(110, min(max(num_w // 2 + 48, 160), (panel_w // 2) - 24))
            draw.line([(badge_center_x - rule_half, rule_y), (badge_center_x - 10, rule_y)], fill=gold_main, width=2)
            draw.line([(badge_center_x + 10, rule_y), (badge_center_x + rule_half, rule_y)], fill=gold_main, width=2)
            draw.polygon([
                (badge_center_x, rule_y - 5),
                (badge_center_x + 5, rule_y),
                (badge_center_x, rule_y + 5),
                (badge_center_x - 5, rule_y),
            ], fill=gold_main)

            # 4. Word-Wrapped Multi-Line Series Title (never cropped onto artwork logo)
            title_lines = [title_block_text]
            chosen_title_size = 34
            title_font = load_ttf(font_serif_path, chosen_title_size)
            max_title_w = panel_w - 16
            for sz in [36, 32, 29, 26, 23, 20]:
                candidate_font = load_ttf(font_serif_path, sz)
                wrapped, fits = wrap_text_lines(
                    title_block_text,
                    lambda t, f=candidate_font: _measure_w(t, f),
                    max_title_w,
                    max_lines=3,
                )
                title_lines = wrapped
                chosen_title_size = sz
                title_font = candidate_font
                if fits:
                    break

            title_fallback = load_ttf(font_fallback_path, chosen_title_size)
            line_h = int(chosen_title_size * 1.32)
            cur_y = rule_y + 28
            for line in title_lines:
                _draw_centered_glyphs(cur_y, line, title_font, title_fallback, (240, 243, 249), shadow_offset=2)
                cur_y += line_h

            # 5. Clean Bottom Subtitle / Part Kicker
            if badge_tag:
                chosen_tag_size = 21
                tag_lines = [badge_tag]
                tag_font = load_ttf(font_sub_path, chosen_tag_size)
                for sz in [21, 19, 17, 15]:
                    tf = load_ttf(font_sub_path, sz)
                    wrapped_t, fits_t = wrap_text_lines(
                        badge_tag,
                        lambda t, f=tf: _measure_w(t, f),
                        max_title_w,
                        max_lines=2,
                    )
                    tag_lines = wrapped_t
                    chosen_tag_size = sz
                    tag_font = tf
                    if fits_t:
                        break
                tag_fallback = load_ttf(font_fallback_path, chosen_tag_size)
                tag_y = min(canvas_h - 54 - (len(tag_lines) - 1) * int(chosen_tag_size * 1.28), cur_y + 16)
                for tline in tag_lines:
                    _draw_centered_glyphs(tag_y, tline, tag_font, tag_fallback, (176, 186, 204), shadow_offset=1)
                    tag_y += int(chosen_tag_size * 1.28)

            img.save(output_jpg_path, "JPEG", quality=95)
            return True

        # Text-based fallback cover
        for y in range(canvas_h):
            r = int(28 - (22 * y / canvas_h))
            g = int(22 - (16 * y / canvas_h))
            b = int(48 - (32 * y / canvas_h))
            draw.line([(0, y), (canvas_w, y)], fill=(r, g, b))

        gold_color = (222, 186, 88)
        draw.rectangle([(24, 24), (canvas_w - 24, canvas_h - 24)], outline=gold_color, width=3)
        draw.rectangle([(34, 34), (canvas_w - 34, canvas_h - 34)], outline=(120, 100, 52), width=1)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        serif_fb = next(
            (p for p in [os.path.join(script_dir, "fonts", "Cinzel.ttf"), "./fonts/Cinzel.ttf"] if os.path.exists(p)),
            None,
        )
        font_title = ImageFont.truetype(serif_fb, 42) if serif_fb else get_font("DejaVuSans-Bold", 42)
        font_sub = get_font("DejaVuSans", 26)

        def _draw_center(text, y_pos, font, color):
            bbox = draw.textbbox((0, 0), text, font=font)
            x_pos = (canvas_w - (bbox[2] - bbox[0])) // 2
            draw.text((x_pos, y_pos), text, font=font, fill=color)

        fb_lines, _ = wrap_text_lines(
            (series_title or "AUDIOBOOK").upper(),
            lambda t: draw.textbbox((0, 0), t, font=font_title)[2],
            canvas_w - 160,
            max_lines=2,
        )
        cy_fb = 140
        for ln in fb_lines:
            _draw_center(ln, cy_fb, font_title, (245, 247, 252))
            cy_fb += 54
        _draw_center(f"CHAPTER {chapter_number}", 320, font_number, gold_color)
        ep_lines, _ = wrap_text_lines(
            chapter_title or "",
            lambda t: draw.textbbox((0, 0), t, font=font_sub)[2],
            canvas_w - 180,
            max_lines=2,
        )
        cy_ep = 485
        for ln in ep_lines:
            _draw_center(ln, cy_ep, font_sub, (205, 210, 220))
            cy_ep += 36
        _draw_center(f"Written by {author}", 615, get_font("DejaVuSans", 20), (150, 158, 174))

        img.save(output_jpg_path, "JPEG", quality=95)
        return True
    except Exception as e:
        print(f"Warning: Failed to generate cover image: {e}")
        return False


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


def build_chunks_with_metadata(
    paragraphs: list,
    paragraphs_display: list = None,
    max_words: int = 120,
    expressions: bool = True,
    expression_intensity: str = "balanced",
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
                "spoken": "\n\n".join(cur_spk),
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
    return chunks


def chunk_text(paragraphs, paragraphs_display=None, max_words=120, expressions=False, expression_intensity="balanced"):
    """
    Backward-compatible chunking wrapper returning `(chunks_spoken, chunks_display)`.
    """
    records = build_chunks_with_metadata(
        paragraphs=paragraphs,
        paragraphs_display=paragraphs_display,
        max_words=max_words,
        expressions=expressions,
        expression_intensity=expression_intensity,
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
    temperature=0.7,
    top_p=0.7,
    chunk_length=250,
    max_retries=5,
):
    """
    Invokes Fish Audio /v1/tts with S2.1 prosody & sampling parameters,
    audio integrity verification, automatic payload fallback, and exponential backoff.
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
        "prosody": {"speed": speed, "volume": 0},
    }

    if format == "opus" and bitrate is not None:
        payload["opus_bitrate"] = -1000 if bitrate == -1000 else int(bitrate * 1000 if bitrate < 1000 else bitrate)
    elif format == "mp3" and bitrate is not None:
        payload["mp3_bitrate"] = int(bitrate if bitrate < 1000 else bitrate // 1000)

    payload = {k: v for k, v in payload.items() if v is not None}
    minimal_keys = {"text", "reference_id", "format", "speed", "normalize", "latency", "opus_bitrate", "mp3_bitrate"}
    word_count = len(text.split())

    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=90)
            if response.status_code == 200:
                valid, reason, _ = validate_audio_bytes(response.content, format, word_count=word_count)
                if valid:
                    return response.content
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

            # Automatic schema fallback if endpoint rejects extended S2 parameters
            if response.status_code in (400, 422) and any(k not in minimal_keys for k in payload):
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
    parser.add_argument("-w", "--max-words", type=int, default=int(cfg.get("max_words_per_chunk", 120)), help="Maximum words per TTS request chunk.")
    parser.add_argument("-e", "--expressions", action="store_true", default=bool(cfg.get("expressions", True)), help="Enable Fish Audio S2.1 inline [emotion] expression tags.")
    parser.add_argument("--no-expressions", action="store_false", dest="expressions", help="Disable inline emotional expression tags.")
    parser.add_argument("--expression-intensity", default=cfg.get("expression_intensity", "balanced"), choices=["off", "subtle", "balanced"], help="Emotion tagging density.")
    parser.add_argument("--temperature", type=float, default=float(cfg.get("temperature", 0.7)), help="Fish Audio sampling temperature.")
    parser.add_argument("--top-p", type=float, default=float(cfg.get("top_p", 0.7)), help="Fish Audio nucleus sampling top_p.")
    parser.add_argument("--chunk-length", type=int, default=int(cfg.get("chunk_length", 250)), help="Fish Audio internal chunk_length.")
    parser.add_argument("--master", action="store_true", dest="master_audio", default=bool(cfg.get("master_audio", True)), help="Synthesize WAV chunks + master dynamics/EBU R128 loudness + single-pass encode.")
    parser.add_argument("--no-master", action="store_false", dest="master_audio", help="Skip WAV mastering and merge direct TTS chunks.")
    parser.add_argument("--target-lufs", type=float, default=float(cfg.get("target_lufs", -16.0)), help="EBU R128 integrated loudness target (LUFS).")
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
    print(f"  • Mastering: {'Enabled (WAV -> 2-Pass ' + str(args.target_lufs) + ' LUFS -> ' + args.format.upper() + ')' if args.master_audio else 'Disabled (Direct ' + args.format.upper() + ')'}")
    print(f"  • S2.1 Tags: {'Enabled (' + args.expression_intensity + ')' if args.expressions else 'Disabled'}")
    print(f"  • Subtitles: {args.align.upper()} alignment (sentence-level)")
    print("============================================================")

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
    cover_out_path = os.path.join(output_dir, f"{output_basename}_cover.jpg")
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
            target_lufs=args.target_lufs,
            target_tp=float(cfg.get("target_tp", -1.5)),
            target_lra=float(cfg.get("target_lra", 11.0)),
            sample_rate=sample_rate,
            title_pause_sec=float(cfg.get("title_pause_sec", 0.65)),
            paragraph_pause_sec=float(cfg.get("paragraph_pause_sec", 0.35)),
            scene_pause_sec=float(cfg.get("scene_pause_sec", 0.95)),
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
