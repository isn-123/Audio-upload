#!/usr/bin/env python3
"""
Advanced Fish Audio TTS Audiobook Generator (Restored YouTube-upload Engine)
Converts HTML, TXT, or ZIP novel chapters into structured audiobooks.
Features: ZIP extraction, BS4 extraction, XML metadata parser, Smart Chunking,
          Idempotent Cache & Resume, Robust API Request retries, direct FFmpeg merge.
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
    PURPLE = '\033[95m'
    CYAN = '\033[96m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    BOLD = '\033[1m'
    END = '\033[0m'


OK = f"{Color.GREEN}[✓]{Color.END}"
INFO = f"{Color.BLUE}[i]{Color.END}"
WARN = f"{Color.YELLOW}[!]{Color.END}"
ERR = f"{Color.RED}[✗]{Color.END}"
SKIP = f"{Color.CYAN}[→]{Color.END}"
TTS = f"{Color.PURPLE}[TTS]{Color.END}"


def clean_text(text: str) -> str:
    """
    Universal Allowlist Text Sanitizer for AI TTS Engines (YouTube-upload behavior).
    Eliminates 100% of special symbols, brackets, markdown, web links, emojis,
    and formatting noise while guaranteeing natural spoken English cadence.
    """
    if not text:
        return ""

    # 1. Unescape HTML entities (&amp;, &quot;, &lt;, &gt;, &#39;, &nbsp;, etc.)
    text = html.unescape(text)

    # 2. Strip HTML tags
    text = re.sub(r'<[^>]+>', ' ', text)

    # 3. Strip URLs / web links / emails
    text = re.sub(r'https?://\S+|www\.\S+|\S+@\S+\.\S+', '', text)

    # 4. Remove translator/promotional notes, scraper watermarks, and author notes
    text = re.sub(r'\b[a-f0-9]{16,64}\b', '', text, flags=re.I)
    text = re.sub(r'^(?:Author|Translator|TL|PR|Editor|Erdiul)[’\']?s?\s*Note\b.*$', '', text, flags=re.I | re.MULTILINE)
    text = re.sub(r'^.*(?:discord\.gg|patreon\.com|Guilty Guild|visit our discord|AllNovelFull|novgo\.net).*$', '', text, flags=re.I | re.MULTILINE)
    text = re.sub(r'\[\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\][^\n]*', '', text, flags=re.I)
    text = re.sub(r'\(\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\)[^\n]*', '', text, flags=re.I)

    # 5. Remove ASCII art borders / status box lines (e.g. +-------+, |====|, +===+)
    text = re.sub(r'^[ \t]*[+\-|/_=\\~*#]{3,}[ \t]*$', '', text, flags=re.MULTILINE)

    # 6. Convert scene dividers / horizontal breaks (***, ---, ===, ___, ~~~, ◆ ◆ ◆, ★ ★ ★) to clean line breaks
    text = re.sub(r'^[ \t]*[*\-_=~#★◆■●✦✧]{3,}[ \t]*$', '\n', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*(?:\*[ \t]*){3,}$', '\n', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*(?:-[ \t]*){3,}$', '\n', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*(?:~[ \t]*){3,}$', '\n', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*(?:=[ \t]*){3,}$', '\n', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*(?:_[ \t]*){3,}$', '\n', text, flags=re.MULTILINE)

    # 7. Natural speech expansion for common symbols & stats
    text = re.sub(r'(\d+)\s*/\s*(\d+)', r'\1 out of \2', text)
    text = re.sub(r'(\d+)%', r'\1 percent', text)
    text = re.sub(r'\b([A-G])\s*\+', r'\1 plus', text)
    text = re.sub(r'\b([A-G])\s*-(?=\s|[.,:;!]|$)', r'\1 minus', text)
    text = re.sub(r'(^|\s)\+(\d+)', r'\1plus \2', text)
    text = re.sub(r'(^|\s)-(\d+)', r'\1minus \2', text)
    text = re.sub(r'^[ \t]*[-=~*#+]{2,}[\]>)]\s*', '', text, flags=re.MULTILINE)

    # 8. Strip emotion and stage-direction tags
    emotion_keywords = r'whispering|laughing|shouting|sad|angry|excited|crying|sighing|gasping|growling|screaming'
    text = re.sub(r'[\[\(]\s*(?:' + emotion_keywords + r')\s*[\]\)]', '', text, flags=re.I)

    # 9. Convert brackets around system text / skills / notifications into natural speech with pauses
    bracket_pairs = [
        (r'\[([^\]\n]+)\]', r'\1, '),
        (r'\{([^\}\n]+)\}', r'\1, '),
        (r'<([^>\n]+)>', r'\1, '),
        (r'【([^】\n]+)】', r'\1, '),
        (r'『([^』\n]+)』', r'\1, '),
        (r'《([^》\n]+)》', r'\1, '),
        (r'〈([^〉\n]+)〉', r'\1, '),
        (r'「([^」\n]+)」', r'"\1"'),
        (r'⟨([^⟩\n]+)⟩', r'\1, '),
        (r'〔([^〕\n]+)〕', r'\1, '),
        (r'〖([^〗\n]+)〗', r'\1, '),
        (r'〘([^〙\n]+)〙', r'\1, '),
    ]
    for pattern, repl in bracket_pairs:
        text = re.sub(pattern, repl, text)

    # 10. Strip markdown formatting: **bold**, *italic*, __underline__, ~~strike~~, `code`
    text = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', text)
    text = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', text)
    text = re.sub(r'~~([^~]+)~~', r'\1', text)
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # 11. UNIVERSAL ALLOWLIST FILTER:
    text = re.sub(r'[^\w\s.,!?:;\'"“”‘’—–\-\…\(\)]', ' ', text)

    # 12. Clean up conflicting punctuation pairs
    text = re.sub(r',\s*:', ':', text)
    text = re.sub(r',\s*;', ';', text)
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r',\s*!', '!', text)
    text = re.sub(r',\s*\?', '?', text)

    # 13. Clean up repeated punctuation & ellipsis glitches
    text = re.sub(r'(^|\n)\s*(\.{2,}|\…+)\s*', r'\1', text)
    text = re.sub(r'([!?])\s*(\.{2,}|\…+)', r'\1', text)
    text = re.sub(r'(\.{2,}|\…+)\s*([\"\'”’])', r'—\2', text)
    text = re.sub(r'(\.{2,}|\…+)', ', ', text)
    text = re.sub(r'!{2,}', '!', text)
    text = re.sub(r'\?{2,}', '?', text)
    text = re.sub(r',+', ',', text)
    text = re.sub(r'([.!?])\s*,+', r'\1', text)
    text = re.sub(r',\s*([.!?])', r'\1', text)
    text = re.sub(r':+', ':', text)
    text = re.sub(r';+', ';', text)
    text = re.sub(r'[-—–]{2,}', '—', text)

    # 14. Normalize spaces around punctuation
    text = re.sub(r'\s+([.,!?:;])', r'\1', text)
    text = re.sub(r'([.,!?:;])(?=[A-Za-z])', r'\1 ', text)

    # 15. Collapse multiple whitespace and empty lines
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n\n', text)

    return text.strip()


def clean_display_text(text: str) -> str:
    """
    Sanitizes text strictly for VISUAL DISPLAY in Reading View subtitles.
    PRESERVES 100% of authentic novel punctuation.
    """
    if not text:
        return ""
    text = html.unescape(text)
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'https?://\S+|www\.\S+|\S+@\S+\.\S+', '', text)
    text = re.sub(r'\b[a-f0-9]{16,64}\b', '', text, flags=re.I)
    text = re.sub(r'^(?:Author|Translator|TL|PR|Editor|Erdiul)[’\']?s?\s*Note\b.*$', '', text, flags=re.I | re.MULTILINE)
    text = re.sub(r'^.*(?:discord\.gg|patreon\.com|Guilty Guild|visit our discord|AllNovelFull|novgo\.net).*$', '', text, flags=re.I | re.MULTILINE)
    text = re.sub(r'\[\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\][^\n]*', '', text, flags=re.I)
    text = re.sub(r'\(\s*(?:TL|PR|TN|EN|Note|Editor|Translator)[\w\s:]*?\)[^\n]*', '', text, flags=re.I)
    text = re.sub(r'^[ \t]*[+\-|/_=\\~*#]{4,}[ \t]*$', '', text, flags=re.MULTILINE)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n\s*\n+', '\n\n', text)
    return text.strip()


def inject_expressions(paragraph):
    """Heuristically injects emotional expression tags into dialogues based on surrounding narrative."""
    dialogue_pattern = re.compile(r'([\"“])([^\"]+?)([\"”])')
    matches = list(dialogue_pattern.finditer(paragraph))
    if not matches:
        return paragraph

    narrative_parts = []
    last_end = 0
    for match in matches:
        start, end = match.span()
        narrative_parts.append(paragraph[last_end:start])
        last_end = end
    narrative_parts.append(paragraph[last_end:])

    narrative_text = " ".join(narrative_parts).lower()

    emotion_maps = [
        ('whispering', ['whisper', 'murmur', 'mutter', 'mumble', 'hiss']),
        ('laughing', ['laugh', 'chuckle', 'giggle', 'grin', 'smile', 'snicker', 'haha']),
        ('shouting', ['shout', 'yell', 'roar', 'scream', 'bellow', 'cry out']),
        ('sad', ['cry', 'sob', 'sigh', 'groan', 'weep', 'sadly', 'dejected']),
        ('angry', ['growl', 'snap', 'angrily', 'furious', 'hissed']),
        ('excited', ['gasp', 'pant', 'thrill', 'excited', 'eager', 'surprised']),
    ]

    detected_emotion = None
    for emotion, keywords in emotion_maps:
        for keyword in keywords:
            if re.search(r'\b' + re.escape(keyword), narrative_text):
                detected_emotion = emotion
                break
        if detected_emotion:
            break

    if not detected_emotion:
        return paragraph

    new_paragraph = ""
    last_end = 0
    for idx, match in enumerate(matches):
        start, end = match.span()
        new_paragraph += paragraph[last_end:start]
        open_quote = match.group(1)
        inner_text = match.group(2)
        close_quote = match.group(3)
        if idx == 0:
            new_paragraph += f"{open_quote}[{detected_emotion}] {inner_text}{close_quote}"
        else:
            new_paragraph += match.group(0)
        last_end = end

    new_paragraph += paragraph[last_end:]
    return new_paragraph


def slugify(text):
    """Converts a string to a clean URL slug (e.g. 'Book Title' -> 'book-title')."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s-]', '', text)
    text = re.sub(r'[\s-]+', '-', text)
    return text.strip('-')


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
            soup = BeautifulSoup(res.text, 'html.parser')
            for img in soup.find_all('img'):
                src = img.get('src') or img.get('data-src') or ""
                alt = img.get('alt') or ""
                if "featured" in src or "series" in src or alt.lower() in ["background", series_title.lower()]:
                    img_res = requests.get(src, headers=headers, timeout=10)
                    if img_res.status_code == 200:
                        ext = ".png" if src.endswith(".png") else ".jpg"
                        poster_path = os.path.join(cache_dir, f"base_poster{ext}")
                        with open(poster_path, 'wb') as f:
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


def split_into_sentences(text):
    """Splits text into sentences, avoiding splitting on abbreviations or list numbers."""
    if not text or not text.strip():
        return []
    abbreviations = (
        r'(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bProf\.)(?<!\bSr\.)(?<!\bJr\.)(?<!\bvs\.)'
        r'(?<!\betc\.)(?<!\beg\.)(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\b\d\.)(?<!\b\d\d\.)'
    )
    sentence_end = re.compile(abbreviations + r'(?<=[.!?])\s+(?=[A-Z\"“‘\'\[])')
    sentences = sentence_end.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(paragraphs, paragraphs_display=None, max_words=100):
    """
    Groups paragraphs/sentences into chunks of max_words size (YouTube-upload behavior).
    Returns (chunks_spoken, chunks_display):
    - chunks_spoken: Cleaned text for AI TTS voice synthesis (joined with \\n\\n).
    - chunks_display: Exact novel text preserving 100% of authentic punctuation for the Reading View.
    """
    if paragraphs_display is None:
        paragraphs_display = paragraphs

    chunks_spoken = []
    chunks_display = []
    current_spoken = []
    current_display = []
    current_word_count = 0

    for p_spk, p_disp_raw in zip(paragraphs, paragraphs_display):
        p_clean = clean_text(p_spk)
        p_disp = clean_display_text(p_disp_raw)
        if not p_clean:
            continue

        p_words = p_clean.split()
        p_word_count = len(p_words)

        if p_word_count > max_words:
            if current_spoken:
                chunks_spoken.append("\n\n".join(current_spoken))
                chunks_display.append("\n\n".join(current_display))
                current_spoken = []
                current_display = []
                current_word_count = 0

            sentences_clean = split_into_sentences(p_clean)
            sentences_disp = split_into_sentences(p_disp)
            if len(sentences_disp) != len(sentences_clean):
                sentences_disp = sentences_clean

            for s_clean, s_disp in zip(sentences_clean, sentences_disp):
                s_words = s_clean.split()
                s_word_count = len(s_words)

                if current_word_count + s_word_count <= max_words:
                    current_spoken.append(s_clean)
                    current_display.append(s_disp)
                    current_word_count += s_word_count
                else:
                    if current_spoken:
                        chunks_spoken.append(" ".join(current_spoken))
                        chunks_display.append(" ".join(current_display))
                        current_spoken = []
                        current_display = []
                        current_word_count = 0

                    current_spoken.append(s_clean)
                    current_display.append(s_disp)
                    current_word_count = s_word_count
        else:
            if current_word_count + p_word_count <= max_words:
                current_spoken.append(p_clean)
                current_display.append(p_disp)
                current_word_count += p_word_count
            else:
                chunks_spoken.append("\n\n".join(current_spoken))
                chunks_display.append("\n\n".join(current_display))
                current_spoken = [p_clean]
                current_display = [p_disp]
                current_word_count = p_word_count

    if current_spoken:
        chunks_spoken.append("\n\n".join(current_spoken))
        chunks_display.append("\n\n".join(current_display))

    return chunks_spoken, chunks_display


def resolve_chapter_metadata(
    xml_metadata: dict | None,
    file_title: str = "",
    input_path: str | None = None,
    series_env: str | None = None,
) -> dict:
    """Resolves series, title, writer, and chapter number with env/filename fallbacks when ComicInfo.xml is absent."""
    xml_meta = xml_metadata or {}
    input_stem = os.path.splitext(os.path.basename(str(input_path or "")))[0].strip()

    series = (xml_meta.get("series") or "").strip()
    if not series or series.lower() == "audiobook":
        env_series = (series_env if series_env is not None else os.environ.get("SERIES_TITLE", "")).strip()
        if env_series and env_series.lower() != "audiobook":
            series = env_series
        else:
            inferred = ""
            for cand in (input_stem, str(file_title or "").strip()):
                if not cand:
                    continue
                m_series = re.match(
                    r"^(.+?)\s+-\s+(?:Vol(?:ume)?s?\.?\s*\d+\s*-\s*)?(?:Chapters?|Episodes?|Ch\.?|Ep\.?)\s*(?:[-–—:]\s*)?\d+\b",
                    cand,
                    re.IGNORECASE,
                )
                if m_series:
                    pot = m_series.group(1).strip()
                    if pot and not re.match(r"^(?:Chapters?|Episodes?|Ch\.?|Ep\.?|Audiobook)\b", pot, re.IGNORECASE):
                        inferred = pot
                        break
            series = inferred or "Audiobook"

    raw_title = (xml_meta.get("title") or file_title or input_stem or "Unknown Title").strip()
    title = raw_title
    if series and series.lower() != "audiobook":
        stripped = re.sub(rf"^{re.escape(series)}\s*(?:[-–—:|]+\s*)", "", title, flags=re.IGNORECASE).strip()
        if stripped:
            title = stripped

    number = str(xml_meta.get("number") or "").strip()
    if not number:
        for cand in (raw_title, title, input_stem):
            if not cand:
                continue
            m_kw = re.search(
                r"\b(?:Chapters?|Episodes?|Ch\.?|Ep\.?)\s*(?:[-–—:]\s*)?0*(\d+(?:\.\d+)?)\b",
                cand,
                re.IGNORECASE,
            )
            if m_kw:
                number = m_kw.group(1)
                break
    if not number:
        for cand in (title, input_stem):
            if not cand:
                continue
            c_no_series = cand
            if series and series.lower() != "audiobook":
                c_no_series = re.sub(rf"^{re.escape(series)}\s*[-–—:|]+\s*", "", c_no_series, flags=re.IGNORECASE).strip()
            m_lead = re.match(r"^0*(\d{1,6})(?=\s*(?:[-_.:\s]|$))", c_no_series)
            if m_lead:
                number = m_lead.group(1)
                break
    if not number:
        number = "1"

    writer = (xml_meta.get("writer") or "").strip() or "Unknown Writer"
    return {
        "title": title,
        "series": series,
        "writer": writer,
        "number": number,
    }


def parse_comic_info(xml_path):
    """Parses ComicInfo.xml metadata for tagging the final audio file."""
    metadata = {
        'title': None,
        'series': None,
        'writer': None,
        'number': None,
    }
    if not os.path.exists(xml_path):
        return metadata
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        for child in root:
            tag = child.tag.split('}')[-1].lower()
            if tag in metadata:
                metadata[tag] = child.text
    except Exception as e:
        print(f"{WARN} Failed to parse ComicInfo.xml: {e}")
    return metadata


def parse_html_file(html_path):
    """Extracts title and content paragraphs from an HTML file."""
    title = ""
    paragraphs = []
    try:
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()

        soup = BeautifulSoup(content, 'html.parser')

        for s in soup(['script', 'style', 'nav', 'header', 'footer', 'iframe', 'button', 'noscript']):
            s.decompose()

        for hidden in soup.find_all(attrs={'style': re.compile(r'display:\s*none|visibility:\s*hidden', re.I)}):
            hidden.decompose()

        h1 = soup.find('h1')
        if h1:
            title = h1.get_text().strip()
        else:
            title_tag = soup.find('title')
            if title_tag:
                title = title_tag.get_text().strip()

        if title:
            paragraphs.append(title)

        p_tags = soup.find_all('p')
        if p_tags:
            for p in p_tags:
                text = p.get_text().strip()
                if not text:
                    continue
                if re.search(r'^(?:Author|Translator|TL|PR|Editor|Erdiul)[’\']?s?\s*Note\b', text, re.I):
                    break
                if re.match(r'^[a-f0-9]{16,64}$', text, re.I):
                    continue
                paragraphs.append(text)
        else:
            text_lines = soup.get_text().split('\n')
            for line in text_lines:
                line = line.strip()
                if not line:
                    continue
                if re.search(r'^(?:Author|Translator|TL|PR|Editor|Erdiul)[’\']?s?\s*Note\b', line, re.I):
                    break
                if re.match(r'^[a-f0-9]{16,64}$', line, re.I):
                    continue
                paragraphs.append(line)
    except Exception as e:
        print(f"{ERR} Error parsing HTML file {html_path}: {e}")

    return title, paragraphs


def parse_txt_file(txt_path):
    """Extracts content paragraphs from a TXT file preserving dialogue, stats, and independent lines."""
    paragraphs = []
    title = os.path.splitext(os.path.basename(txt_path))[0]
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            content = f.read()

        raw_lines = content.split('\n')
        current_para = []

        def is_independent_line(line_str):
            l = line_str.strip()
            if not l:
                return False
            if l.startswith(('===', '---', '***', '###', '___', '~~~', '==', '--')):
                return True
            if re.match(r'^[A-Za-z\s]{1,25}\s*:\s*.+', l):
                return True
            if re.match(r'^(\d+[\.\)]|[-*•–—]|--[\]>])\s*.+', l):
                return True
            if l.startswith(('[', '{', '【', '『', '「')):
                return True
            return False

        for line in raw_lines:
            line_str = line.strip()
            if not line_str:
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
            elif is_independent_line(line_str):
                if current_para:
                    paragraphs.append(" ".join(current_para))
                    current_para = []
                paragraphs.append(line_str)
            else:
                if current_para and re.search(r'[.!?…\"”’\']$', current_para[-1]):
                    paragraphs.append(" ".join(current_para))
                    current_para = [line_str]
                else:
                    current_para.append(line_str)

        if current_para:
            paragraphs.append(" ".join(current_para))
    except Exception as e:
        print(f"{ERR} Error reading TXT file {txt_path}: {e}")
    return title, [p.strip() for p in paragraphs if p.strip()]


def extract_input_source(input_path):
    """Handles file detection and unzipping. Returns: (temp_dir, html_or_txt_file, metadata_dict)."""
    temp_dir_obj = None
    extracted_file = None
    metadata = {}

    if not os.path.exists(input_path):
        print(f"{ERR} Input path does not exist: {input_path}")
        sys.exit(1)

    if os.path.isdir(input_path):
        zips = [f for f in os.listdir(input_path) if f.endswith('.zip') and not f.startswith('._')]
        if zips:
            input_path = os.path.join(input_path, zips[0])
            print(f"{INFO} Directory passed, auto-selected ZIP: {input_path}")
        else:
            htmls = [f for f in os.listdir(input_path) if (f.endswith('.html') or f.endswith('.htm')) and not f.startswith('._')]
            if htmls:
                input_path = os.path.join(input_path, htmls[0])
                print(f"{INFO} Directory passed, auto-selected HTML: {input_path}")

    if zipfile.is_zipfile(input_path):
        temp_dir_obj = tempfile.TemporaryDirectory()
        print(f"{INFO} Extracting zip archive: {os.path.basename(input_path)}")
        with zipfile.ZipFile(input_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir_obj.name)

        xml_files = []
        html_files = []
        txt_files = []

        for root, _, files in os.walk(temp_dir_obj.name):
            for file in files:
                path = os.path.join(root, file)
                if file.endswith('.xml') and not file.startswith('._'):
                    xml_files.append(path)
                elif (file.endswith('.html') or file.endswith('.htm')) and not file.startswith('._'):
                    html_files.append(path)
                elif file.endswith('.txt') and not file.startswith('._'):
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


def call_tts_api(api_key, text, reference_id, model="s2.1-pro-free", speed=1.0, latency="balanced", format="opus", bitrate=None, max_retries=5):
    """Invokes the Fish Audio TTS API cleanly (YouTube-upload behavior) with exponential backoff retries."""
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
    }

    if format == "opus":
        if bitrate is not None:
            if bitrate == -1000:
                payload["opus_bitrate"] = -1000
            else:
                payload["opus_bitrate"] = int(bitrate * 1000 if bitrate < 1000 else bitrate)
    elif format == "mp3":
        if bitrate is not None:
            payload["mp3_bitrate"] = int(bitrate if bitrate < 1000 else bitrate // 1000)

    payload = {k: v for k, v in payload.items() if v is not None}

    delay = 2.0
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=90)
            if response.status_code == 200:
                audio_bytes = response.content
                if audio_bytes and not audio_bytes[:64].lstrip().lower().startswith((b"<!doctype", b"<html", b"{", b"[", b"error")):
                    return audio_bytes
                print(f"{WARN} Non-audio 200 response on attempt {attempt}/{max_retries}, retrying...")
                if attempt < max_retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise Exception("Fish Audio returned non-audio payload.")

            try:
                err_data = response.json()
                err_msg = err_data.get("message") or err_data.get("detail") or response.text
            except Exception:
                err_msg = response.text

            print(f"{WARN} API Error {response.status_code} on attempt {attempt}/{max_retries}: {err_msg}")

            if response.status_code in [429, 500, 502, 503, 504]:
                print(f"{INFO} Retrying in {delay:.1f}s...")
                time.sleep(delay)
                delay *= 2
                continue
            else:
                raise Exception(f"Fatal API Error {response.status_code}: {err_msg}")

        except requests.RequestException as e:
            print(f"{WARN} Network error on attempt {attempt}/{max_retries}: {e}")
            if attempt == max_retries:
                raise e
            print(f"{INFO} Retrying in {delay:.1f}s...")
            time.sleep(delay)
            delay *= 2

    raise Exception(f"Failed to generate speech after {max_retries} attempts.")


def get_text_hash(text):
    """Generates sha256 checksum for the text chunk."""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def check_ffmpeg():
    """Validates if FFmpeg is installed and accessible."""
    return shutil.which("ffmpeg") is not None


def main():
    cfg = load_config()

    parser = argparse.ArgumentParser(
        description="Advanced Novel-to-Audiobook generator using Fish Audio API (YouTube-upload engine).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", help="Path to ZIP, HTML, or TXT file. Auto-detects in current dir if omitted.")
    parser.add_argument("-o", "--output", help="Output audio file path. Defaults to Series/Title matching or input name.")
    parser.add_argument("-f", "--format", default=cfg.get("format", "opus"), choices=["mp3", "opus", "wav"], help="Output audio format.")
    parser.add_argument("-b", "--bitrate", type=int, default=cfg.get("bitrate"), help="Bitrate (default: 64 for opus, 128 for mp3).")
    default_api_key = os.environ.get("FISH_AUDIO_API_KEY") or os.environ.get("FISH_API_KEY") or cfg.get("api_key", "")
    parser.add_argument("-k", "--api-key", default=default_api_key, help="Fish Audio API Key.")
    parser.add_argument("-v", "--voice-id", default=cfg.get("voice_id", "fb4f1d2e535b4cfd89bb9e0d169f4e9f"), help="Fish Audio Reference Voice ID.")
    parser.add_argument("-m", "--model", default=cfg.get("model", "s2.1-pro-free"), help="Fish Audio TTS Model.")
    parser.add_argument("-s", "--speed", type=float, default=float(cfg.get("speed", 1.0)), help="Speech speed multiplier.")
    parser.add_argument("-l", "--latency", default=cfg.get("latency", "balanced"), choices=["normal", "balanced", "low"], help="Latency selection.")
    parser.add_argument("-w", "--max-words", type=int, default=int(cfg.get("max_words_per_chunk", 100)), help="Maximum words per TTS request chunk.")
    parser.add_argument("-e", "--expressions", action="store_true", default=bool(cfg.get("expressions", False)), help="Enable heuristic emotional tags injection.")
    parser.add_argument("--no-expressions", action="store_false", dest="expressions", help="Disable heuristic emotional tags injection.")
    parser.add_argument("-t", "--threads", type=int, default=int(cfg.get("threads", 16)), help="Number of parallel TTS worker threads.")
    parser.add_argument("--keep-cache", action="store_true", help="Keep intermediate chunk cache files after merging.")
    # Accepted for compatibility with workflow / orchestrator invocations
    parser.add_argument("--align", default="cadence", choices=["cadence", "whisper"], help="Subtitle timestamp alignment mode.")
    parser.add_argument("--master", action="store_true", dest="compat_master", default=False, help="No-op compatibility flag.")
    parser.add_argument("--no-master", action="store_false", dest="compat_master", help="No-op compatibility flag.")

    args = parser.parse_args()

    if args.bitrate is None:
        args.bitrate = 64 if args.format == "opus" else 128

    print(f"\n{Color.BOLD}{Color.PURPLE}============================================================{Color.END}")
    print(f"{Color.BOLD}{Color.CYAN}       🎵 FISH AUDIO ADVANCED AUDIOBOOK GENERATOR 🎵{Color.END}")
    print(f"{Color.BOLD}{Color.PURPLE}============================================================{Color.END}")

    if not check_ffmpeg():
        print(f"{ERR} FFmpeg was not found on your system! Merging audio chunks requires FFmpeg.")
        sys.exit(1)

    if not args.api_key:
        print(f"{ERR} FISH_AUDIO_API_KEY is required (set env FISH_AUDIO_API_KEY or pass -k).")
        sys.exit(1)

    if not args.input:
        zip_files, html_files, txt_files = [], [], []
        try:
            for entry in os.scandir('.'):
                if entry.is_file() and not entry.name.startswith('._'):
                    if entry.name.endswith('.zip'):
                        zip_files.append(entry.path)
                    elif entry.name.endswith(('.html', '.htm')):
                        html_files.append(entry.path)
                    elif entry.name.endswith('.txt'):
                        txt_files.append(entry.path)
                elif entry.is_dir() and not entry.name.startswith('.'):
                    for sub_entry in os.scandir(entry.path):
                        if sub_entry.is_file() and not sub_entry.name.startswith('._'):
                            if sub_entry.name.endswith('.zip'):
                                zip_files.append(sub_entry.path)
                            elif sub_entry.name.endswith(('.html', '.htm')):
                                html_files.append(sub_entry.path)
                            elif sub_entry.name.endswith('.txt'):
                                txt_files.append(sub_entry.path)
        except Exception as e:
            print(f"Warning during file scanning: {e}")

        if zip_files:
            args.input = zip_files[0]
        elif html_files:
            args.input = html_files[0]
        elif txt_files:
            args.input = txt_files[0]
        else:
            print(f"{ERR} No input file specified and no ZIP/HTML/TXT files found.")
            parser.print_help()
            sys.exit(1)

    # 1. Extract ZIP or setup direct files
    temp_dir_obj, extracted_file, xml_metadata = extract_input_source(args.input)

    # 2. Parse file content
    if extracted_file.endswith(('.html', '.htm', '.xhtml')):
        file_title, paragraphs = parse_html_file(extracted_file)
    else:
        file_title, paragraphs = parse_txt_file(extracted_file)

    paragraphs_display = list(paragraphs)

    if args.expressions:
        print(f"{INFO} Analyzing narration to inject emotional expressions into voice generation...")
        paragraphs_spoken = [inject_expressions(p) for p in paragraphs]
    else:
        paragraphs_spoken = list(paragraphs)

    resolved_meta = resolve_chapter_metadata(xml_metadata, file_title=file_title, input_path=extracted_file or args.input)
    meta_title = resolved_meta["title"]
    meta_series = resolved_meta["series"]
    meta_writer = resolved_meta["writer"]
    meta_number = resolved_meta["number"]

    if meta_writer == "Unknown Writer" and meta_series and meta_series != "Audiobook":
        try:
            from novel_info_manager import get_novel_info
            resolved_info = get_novel_info(meta_series)
            if resolved_info and resolved_info.get("author"):
                meta_writer = resolved_info["author"]
        except Exception:
            pass

    if not args.output:
        clean_series = sanitize_filename_component(meta_series)
        clean_title = sanitize_filename_component(meta_title)
        if clean_series and clean_series != "Audiobook":
            args.output = f"{clean_series} - {clean_title}.{args.format}"
        else:
            args.output = f"{clean_title}.{args.format}"

    output_path = os.path.abspath(args.output)
    output_dir = os.path.dirname(output_path)
    output_basename = os.path.splitext(os.path.basename(output_path))[0]
    cache_dir = os.path.join(output_dir, f"{output_basename}_cache")
    os.makedirs(cache_dir, exist_ok=True)
    manifest_path = os.path.join(cache_dir, "state.json")

    # 4. Smart Chunking (exact YouTube-upload chunk_text)
    chunks, chunks_display = chunk_text(paragraphs_spoken, paragraphs_display=paragraphs_display, max_words=args.max_words)
    total_words = sum(len(c.split()) for c in chunks)
    estimated_minutes = int(total_words / 150)
    estimated_seconds = int((total_words / 150 - estimated_minutes) * 60)

    print(f"\n{Color.BOLD}📖 Book Metadata:{Color.END}")
    print(f"  • Series:  {Color.BOLD}{meta_series}{Color.END}")
    print(f"  • Chapter: {Color.BOLD}{meta_title}{Color.END}")
    print(f"  • Author:  {meta_writer}")
    print(f"  • Track #: {meta_number}")
    print(f"\n{Color.BOLD}🎙️ Processing Statistics:{Color.END}")
    print(f"  • Source Paragraphs: {len(paragraphs)}")
    print(f"  • Generated Chunks:  {len(chunks)}")
    print(f"  • Total Word Count:  {total_words} words (approx. {estimated_minutes}m {estimated_seconds}s)")
    print(f"  • Output Location:   {output_path}")
    print(f"  • Cache Directory:   {cache_dir}")
    print(f"\n{Color.BOLD}⚙️ API Config:{Color.END}")
    print(f"  • Model:     {args.model}")
    print(f"  • Voice ID:  {args.voice_id}")
    print(f"  • Format:    {args.format.upper()} ({args.bitrate} kbps)")
    print(f"  • Speed:     {args.speed}x")
    print(f"  • Latency:   {args.latency}")
    print(f"  • Max Words: {args.max_words}")
    print(f"  • Parallel:  {args.threads} threads")
    print(f"  • Emotions:  {'Enabled' if args.expressions else 'Disabled'}")
    print("============================================================")

    cached_chunks = {}
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, 'r', encoding='utf-8') as f:
                state = json.load(f)
                if (
                    state.get("reference_id") == args.voice_id
                    and state.get("model") == args.model
                    and state.get("speed") == args.speed
                    and state.get("format") == args.format
                    and state.get("bitrate") == args.bitrate
                ):
                    cached_chunks = state.get("chunks", {})
                else:
                    print(f"{WARN} Voice settings changed. Invalidating cache...")
        except Exception as e:
            print(f"{WARN} State manifest corrupt or unreadable: {e}")

    print(f"\n{Color.BOLD}▶ Starting synthesis (using {args.threads} parallel threads)...{Color.END}")
    manifest_lock = threading.Lock()
    print_lock = threading.Lock()

    def process_chunk(idx, chunk_content):
        chunk_filename = f"chunk_{idx:03d}.{args.format}"
        chunk_path = os.path.join(cache_dir, chunk_filename)
        current_hash = get_text_hash(chunk_content)
        chunk_word_count = len(chunk_content.split())

        cache_valid = False
        with manifest_lock:
            if str(idx) in cached_chunks:
                cached_info = cached_chunks[str(idx)]
                if cached_info.get("text_hash") == current_hash:
                    if os.path.exists(chunk_path) and os.path.getsize(chunk_path) > 0:
                        cache_valid = True

        if cache_valid:
            with print_lock:
                print(f"{SKIP} Chunk {idx + 1:03d}/{len(chunks):03d} cached: skipped ({chunk_word_count} words)")
            return chunk_filename

        with print_lock:
            print(f"{TTS} Generating chunk {idx + 1:03d}/{len(chunks):03d} ({chunk_word_count} words)...")

        audio_data = call_tts_api(
            api_key=args.api_key,
            text=chunk_content,
            reference_id=args.voice_id,
            model=args.model,
            speed=args.speed,
            latency=args.latency,
            format=args.format,
            bitrate=args.bitrate,
        )

        with open(chunk_path, 'wb') as f:
            f.write(audio_data)

        with manifest_lock:
            cached_chunks[str(idx)] = {
                "text_hash": current_hash,
                "word_count": chunk_word_count,
                "filename": chunk_filename,
            }
            state_manifest = {
                "reference_id": args.voice_id,
                "model": args.model,
                "speed": args.speed,
                "format": args.format,
                "bitrate": args.bitrate,
                "chunks": cached_chunks,
            }
            with open(manifest_path, 'w', encoding='utf-8') as f:
                json.dump(state_manifest, f, indent=2)

        with print_lock:
            print(f"{OK} Chunk {idx + 1:03d}/{len(chunks):03d} complete!")
        return chunk_filename

    chunk_filenames = [f"chunk_{i:03d}.{args.format}" for i in range(len(chunks))]
    completed_chunks_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.threads) as executor:
        futures = {executor.submit(process_chunk, idx, content): idx for idx, content in enumerate(chunks)}
        for future in concurrent.futures.as_completed(futures):
            completed_chunks_count += 1
            try:
                future.result()
                try:
                    from telegram_tracker import notify_progress
                    pct = int((completed_chunks_count / max(1, len(chunks))) * 48)
                    notify_progress(
                        1,
                        "TTS Voice Synthesis",
                        pct,
                        f"Synthesized chunk {completed_chunks_count}/{len(chunks)} ({int(completed_chunks_count / len(chunks) * 100)}%)",
                        novel=meta_series,
                        chapters=meta_title,
                    )
                except Exception:
                    pass
            except Exception as e:
                print(f"{ERR} Synthesis aborted due to error in worker thread: {e}")
                sys.exit(1)

    # 6. Concatenate using FFmpeg and add metadata
    print(f"\n{Color.BOLD}▶ Merging chunks...{Color.END}")
    subtitles_out_path = os.path.join(output_dir, f"{output_basename}_subtitles.json")
    subtitles_data = []
    try:
        def get_chunk_duration(p):
            return float(get_audio_duration(p) or 0.0)

        def estimate_sentence_speech_weight(sentence: str) -> float:
            words = sentence.split()
            if not words:
                return 0.1
            char_count = sum(len(w) for w in words)
            base_weight = (len(words) * 0.28) + (char_count * 0.015)
            stops = len(re.findall(r'[.!?]+', sentence))
            base_weight += stops * 0.65
            mid_pauses = len(re.findall(r'[,;:—–]|\.\.\.', sentence))
            base_weight += mid_pauses * 0.35
            quotes = len(re.findall(r'["\'“”‘’]', sentence))
            if quotes >= 2:
                base_weight += 0.25
            return max(0.4, base_weight)

        def extract_chapter_paragraphs(text: str) -> list:
            if not text:
                return []
            paras = [p.strip() for p in re.split(r'\n\s*\n|\n', text) if p.strip()]
            return paras if paras else [text.strip()]

        cumulative_time = 0.0
        for c_text, fname in zip(chunks_display, chunk_filenames):
            chunk_full_path = os.path.join(cache_dir, fname)
            chunk_dur = get_chunk_duration(chunk_full_path)
            raw_sentences = extract_chapter_paragraphs(c_text) or [c_text.strip()]
            sentence_weights = [estimate_sentence_speech_weight(s) for s in raw_sentences]
            total_chunk_weight = sum(sentence_weights) or 1.0
            chunk_offset = 0.0
            for s, s_w in zip(raw_sentences, sentence_weights):
                s_dur = (s_w / total_chunk_weight) * chunk_dur
                s_start = cumulative_time + chunk_offset
                s_end = s_start + s_dur
                subtitles_data.append({
                    "text": s,
                    "start": round(s_start, 3),
                    "end": round(s_end, 3),
                })
                chunk_offset += s_dur
            cumulative_time += chunk_dur

        with open(subtitles_out_path, 'w', encoding='utf-8') as sub_f:
            json.dump(subtitles_data, sub_f, indent=2, ensure_ascii=False)
        print(f"{OK} Generated speech-cadence synchronized subtitle manifest: {Color.BOLD}{os.path.basename(subtitles_out_path)}{Color.END}")
    except Exception as e:
        print(f"{WARN} Could not build subtitles manifest: {e}")

    concat_list_path = os.path.join(cache_dir, "concat_list.txt")
    with open(concat_list_path, 'w', encoding='utf-8') as f:
        for fname in chunk_filenames:
            full_chunk_path = os.path.abspath(os.path.join(cache_dir, fname))
            escaped_path = full_chunk_path.replace("'", "'\\''")
            f.write(f"file '{escaped_path}'\n")

    input_dir = temp_dir_obj.name if temp_dir_obj else (os.path.dirname(os.path.abspath(args.input)) if args.input else None)

    cover_ext = str(cfg.get("cover_format", "webp")).lower().lstrip(".")
    if cover_ext not in ("webp", "jpg", "jpeg", "png"):
        cover_ext = "webp"
    cover_out_path = os.path.join(output_dir, f"{output_basename}_cover.{cover_ext}")
    print(f"{INFO} Generating cover art image: {Color.BOLD}{os.path.basename(cover_out_path)}{Color.END}")
    cover_generated = generate_cover_image(
        series_title=meta_series,
        chapter_title=meta_title,
        chapter_number=meta_number,
        author=meta_writer,
        output_jpg_path=cover_out_path,
        cache_dir=cache_dir,
        input_dir=input_dir,
    )

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "concat", "-safe", "0",
        "-i", concat_list_path,
    ]
    if cover_generated and args.format == "mp3":
        cmd.extend(["-i", cover_out_path])
        cmd.extend([
            "-map", "0:a",
            "-map", "1:v",
            "-c:a", "copy",
            "-c:v", "copy",
            "-id3v2_version", "3",
            "-metadata:s:v", "title=Album cover",
            "-metadata:s:v", "comment=Cover (Front)",
        ])
    elif args.format == "opus":
        cmd.extend([
            "-map", "0:a",
            "-c:a", "libopus",
            "-b:a", f"{args.bitrate}k",
            "-vbr", "on",
        ])
    else:
        cmd.extend(["-map", "0:a", "-c:a", "copy"])

    if meta_title:
        cmd.extend(["-metadata", f"title={meta_title}"])
    if meta_series:
        cmd.extend(["-metadata", f"album={meta_series}"])
    if meta_writer:
        cmd.extend(["-metadata", f"artist={meta_writer}"])
    if meta_number:
        cmd.extend(["-metadata", f"track={meta_number}"])
    cmd.append(output_path)

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        print(f"{ERR} FFmpeg Concat failed: {result.stderr}")
        sys.exit(1)

    print(f"{OK} Audiobook successfully created!")
    print(f"{INFO} File: {Color.BOLD}{output_path}{Color.END}")

    srt_file = os.path.splitext(subtitles_out_path)[0] + ".srt"
    lrc_file = os.path.splitext(subtitles_out_path)[0] + ".lrc"
    lrc_text = ""
    raw_transcript = ""
    if subtitles_data:
        generate_srt_from_subtitles(subtitles_data, srt_file)
        lrc_text = generate_lrc_from_subtitles(subtitles_data, lrc_file)
        raw_transcript = "\n".join([item.get("text", "") for item in subtitles_data if item.get("text")])

    total_dur = get_audio_duration(output_path) or 0.0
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

    print(f"\n{Color.BOLD}{Color.GREEN}✨ ALL DONE! Enjoy your Audiobook! ✨{Color.END}\n")


if __name__ == '__main__':
    main()
