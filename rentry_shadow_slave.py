#!/usr/bin/env python3
"""
Exclusive Shadow Slave Rentry Chapter Extractor & Audiobook Pipeline Runner.

Fetches series metadata (cover, info, custom .otf font, thumbnail background) directly from
the dedicated Shadow Slave GDrive Metadata folder, polls Rentry (<N>ss on rentry.org with
rentry.co fallback), skips placeholder pages without real story paragraphs, formats
chapters starting with "Chapter - <N> - <Title>", and delegates synthesis + upload +
NovelsStream sync to generate_and_upload.py and trigger_novels_stream_sync.py.
"""

import argparse
import html as html_lib
from html.parser import HTMLParser
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

SERIES_TITLE = "Shadow Slave"
SHADOW_SLAVE_METADATA_URL = "https://gdrive-index-worker.cloud-dl.workers.dev/?id=1B-XvwaUiEi6d4F1q3fkt9UmbMhy2iZLu"
RENTRY_DOMAINS = ("https://rentry.org", "https://rentry.co")
RENTRY_SUFFIX = "ss"
DEFAULT_FLOOR_CHAPTER = 3263
MAX_PLAUSIBLE_CHAPTER = 5000
_IGNORED_RECORD_RE = re.compile(r"(?:\bDEMO\b|\bstatus\b|Chapter\s*0*(?:888\d|999\d))", re.I)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/json,*/*;q=0.8",
}


def _http_get_bytes(url: str, timeout: int = 20) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as err:
        return err.code, b""


def fetch_shadow_slave_metadata(
    metadata_url: str = SHADOW_SLAVE_METADATA_URL,
    novel_dir: str = "./novel",
    fonts_dir: str = "./fonts",
) -> dict:
    """Downloads Shadow Slave cover, thumb_bg, novelInfo.txt, and .otf font from GDrive worker."""
    status, raw = _http_get_bytes(metadata_url, timeout=25)
    if status != 200 or not raw:
        raise RuntimeError(f"Failed fetching Shadow Slave metadata ({status}) from {metadata_url}")

    payload = json.loads(raw.decode("utf-8"))
    items = payload.get("items") or []
    os.makedirs(novel_dir, exist_ok=True)
    os.makedirs(fonts_dir, exist_ok=True)

    downloaded: dict[str, list[str]] = {"cover": [], "thumb_bg": [], "info": [], "font": []}
    for it in items:
        if not isinstance(it, dict):
            continue
        name = str(it.get("name") or "").strip()
        dl_url = str(it.get("download") or "").strip()
        if not dl_url and it.get("id"):
            dl_url = f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={it['id']}"
        if not name or not dl_url:
            continue

        low = name.lower()
        targets: list[tuple[str, str]] = []
        ext = os.path.splitext(name)[1] or ""
        if low.startswith("cover") and low.endswith((".jpg", ".jpeg", ".png", ".webp")):
            targets = [
                ("cover", os.path.join(novel_dir, f"{SERIES_TITLE}_cover{ext}")),
                ("cover", os.path.join(novel_dir, name)),
                ("cover", name),
            ]
        elif "thumb_bg" in low and low.endswith((".jpg", ".jpeg", ".png", ".webp")):
            targets = [
                ("thumb_bg", os.path.join(novel_dir, f"{SERIES_TITLE}_thumb_bg{ext}")),
                ("thumb_bg", os.path.join(novel_dir, name)),
                ("thumb_bg", name),
            ]
        elif low == "novelinfo.txt" or low.endswith("_info.txt"):
            targets = [
                ("info", os.path.join(novel_dir, f"{SERIES_TITLE}_info.txt")),
                ("info", os.path.join(novel_dir, "novelInfo.txt")),
                ("info", "novelInfo.txt"),
            ]
        elif low.endswith((".otf", ".ttf")):
            targets = [
                ("font", os.path.join(fonts_dir, name)),
                ("font", os.path.join(novel_dir, name)),
            ]

        if not targets:
            continue
        f_status, data = _http_get_bytes(dl_url, timeout=25)
        if f_status != 200 or not data:
            print(f"[!] Warning: metadata asset '{name}' returned HTTP {f_status}", flush=True)
            continue
        for kind, dest in targets:
            parent = os.path.dirname(dest)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(data)
            downloaded[kind].append(dest)
        print(f"[✓] Shadow Slave metadata '{name}' synced ({len(data)} bytes)", flush=True)

    return downloaded


def _extract_rentry_slug(href: str) -> str | None:
    m = re.search(r"(?:rentry\.(?:co|org)|^)/?([A-Za-z0-9_-]+)/?$", str(href or "").strip(), re.I)
    return m.group(1) if m else None


def _clean_chapter_heading(heading_text: str, expected_chapter: int | None = None) -> tuple[int | None, str]:
    raw = re.sub(r"\s+", " ", html_lib.unescape(heading_text or "").replace("¶", "")).strip()
    if not raw:
        return expected_chapter, ""

    m = re.match(r"^(?:Shadow\s+Slave\s*[-–—:]\s*)?(?:Chapter\s*[-–—:]?\s*)?(\d+)\s*(?:[-–—:]\s*(.*)|(.+))?$", raw, re.I)
    if m:
        ch_num = int(m.group(1))
        title = (m.group(2) if m.group(2) is not None else (m.group(3) or "")).strip(" -–—:")
        return ch_num, title
    return expected_chapter, raw


_BLOCK_TAGS = ("h1", "h2", "h3", "p", "blockquote", "li")
_VOID_TAGS = frozenset(("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"))


class _RentryHtmlExtractor(HTMLParser):
    """Stdlib HTML parser extracting <title> and article block/link structure without external deps."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.title_parts: list[str] = []
        self._in_title = False
        self.has_container = False
        self._dom_depth = 0
        self._container_depths: list[int] = []
        self._ignored_depths: list[int] = []
        self._permalink_depths: list[int] = []
        self._block_stack: list[dict] = []
        self._link_stack: list[dict] = []
        self.blocks: list[dict] = []

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        is_void = t in _VOID_TAGS
        if not is_void:
            self._dom_depth += 1

        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        elem_id = attr_map.get("id", "").strip()

        if t == "title":
            self._in_title = True
            return
        if t in ("script", "style", "noscript", "svg") or bool(classes & {"warning-box", "warning-types", "warning-options", "modal", "modal-dialog"}):
            if not is_void:
                self._ignored_depths.append(self._dom_depth)
            return

        if t == "article" and not self.has_container:
            self.has_container = True
            if not is_void:
                self._container_depths.append(self._dom_depth)
            return

        if ("entry-text" in classes or elem_id == "entry-text") and not self.has_container:
            self.has_container = True
            if not is_void:
                self._container_depths.append(self._dom_depth)
            return

        if not self._container_depths or self._ignored_depths or self._permalink_depths:
            return

        if t == "a":
            if "headerlink" in classes:
                if not is_void:
                    self._permalink_depths.append(self._dom_depth)
                return
            self._link_stack.append({"href": attr_map.get("href", ""), "parts": [], "depth": self._dom_depth})
            return

        if t == "br" and self._block_stack:
            self._block_stack[-1]["parts"].append(" ")
            return

        if t in _BLOCK_TAGS:
            self._block_stack.append({"tag": t, "parts": [], "links": [], "depth": self._dom_depth})

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in _VOID_TAGS:
            return
        closing_depth = self._dom_depth
        self._dom_depth = max(0, self._dom_depth - 1)

        if t == "title":
            self._in_title = False
        while self._link_stack and self._link_stack[-1]["depth"] >= closing_depth:
            link = self._link_stack.pop()
            link_txt = re.sub(r"\s+", " ", html_lib.unescape("".join(link["parts"]))).strip()
            if self._block_stack and link["href"]:
                self._block_stack[-1]["links"].append((link["href"], link_txt))
        while self._block_stack and self._block_stack[-1]["depth"] >= closing_depth:
            blk = self._block_stack.pop()
            blk_txt = re.sub(r"\s+", " ", html_lib.unescape("".join(blk["parts"]))).strip()
            if blk_txt or blk["links"]:
                self.blocks.append({"tag": blk["tag"], "text": blk_txt, "links": blk["links"]})
        while self._permalink_depths and self._permalink_depths[-1] >= closing_depth:
            self._permalink_depths.pop()
        while self._ignored_depths and self._ignored_depths[-1] >= closing_depth:
            self._ignored_depths.pop()
        while self._container_depths and self._container_depths[-1] >= closing_depth:
            self._container_depths.pop()

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
            return
        if not self._container_depths or self._ignored_depths or self._permalink_depths:
            return
        if self._link_stack:
            self._link_stack[-1]["parts"].append(data)
        if self._block_stack:
            self._block_stack[-1]["parts"].append(data)

    def handle_entityref(self, name):
        self.handle_data(f"&{name};")

    def handle_charref(self, name):
        self.handle_data(f"&#{name};")


def _is_rentry_nav_block(block: dict) -> tuple[bool, str | None]:
    txt = str(block.get("text") or "").strip()
    links = block.get("links") or []
    if not links:
        if re.fullmatch(r"\d+\s*ss", txt, re.I):
            return True, f"{re.match(r'(\d+)', txt).group(1)}ss"
        return False, None

    combined_link_text = " ".join(link_txt for _, link_txt in links).strip()
    if len(links) == 1 and len(txt) <= len(combined_link_text) + 4:
        slug = _extract_rentry_slug(links[0][0])
        if slug:
            return True, slug
    return False, None


def parse_rentry_chapter_html(html_text: str, expected_chapter: int | None = None) -> dict:
    """
    Parses a Rentry chapter HTML page cleanly, distinguishing unpublished placeholders
    (such as `3263ss` containing only <h1>3263</h1> and prev/next links) from live chapters.
    """
    parser = _RentryHtmlExtractor()
    parser.feed(html_text or "")
    parser.close()

    page_title = re.sub(r"\s+", " ", html_lib.unescape("".join(parser.title_parts))).strip()
    if page_title.lower() in ("what", "404", "not found", "error 404"):
        return {
            "chapter": expected_chapter,
            "title": "",
            "published": False,
            "paragraphs": [],
            "word_count": 0,
            "prev_slug": None,
            "next_slug": None,
            "formatted_text": "",
        }

    blocks = parser.blocks
    if not parser.has_container or not blocks:
        return {
            "chapter": expected_chapter,
            "title": "",
            "published": False,
            "paragraphs": [],
            "word_count": 0,
            "prev_slug": None,
            "next_slug": None,
            "formatted_text": "",
        }

    heading_text = ""
    for b in blocks:
        if b["tag"] in ("h1", "h2", "h3") and b["text"]:
            heading_text = b["text"]
            break

    prev_slug = None
    next_slug = None
    story_paragraphs: list[str] = []

    parsed_ch, parsed_title = _clean_chapter_heading(heading_text or page_title, expected_chapter)

    for idx, blk in enumerate(blocks):
        if blk["tag"] in ("h1", "h2", "h3"):
            continue
        is_nav, nav_slug = _is_rentry_nav_block(blk)
        if is_nav:
            if nav_slug:
                num_m = re.match(r"(\d+)", nav_slug)
                nav_num = int(num_m.group(1)) if num_m else None
                if parsed_ch is not None and nav_num is not None:
                    if nav_num < parsed_ch:
                        prev_slug = nav_slug
                    elif nav_num > parsed_ch:
                        next_slug = nav_slug
                elif not story_paragraphs:
                    prev_slug = nav_slug
                else:
                    next_slug = nav_slug
            continue

        txt = blk["text"]
        if not txt:
            continue
        if idx <= 2 and parsed_ch is not None and not parsed_title:
            c_num, c_title = _clean_chapter_heading(txt, parsed_ch)
            if c_num == parsed_ch and c_title and len(txt) < 120:
                parsed_title = c_title
                continue
        if parsed_ch is not None and parsed_title:
            normalized_heading = re.sub(r"\W+", "", f"{parsed_ch}{parsed_title}").lower()
            normalized_txt = re.sub(r"\W+", "", txt).lower()
            if normalized_txt == normalized_heading:
                continue
        story_paragraphs.append(txt)

    word_count = sum(len(p.split()) for p in story_paragraphs)
    published = bool(
        len(story_paragraphs) >= 3
        and word_count >= 80
        and (bool(parsed_title) or len(story_paragraphs) >= 8)
    )

    if parsed_ch is not None and parsed_title:
        header_line = f"Chapter - {parsed_ch} - {parsed_title}"
    elif parsed_ch is not None:
        header_line = f"Chapter - {parsed_ch}"
    else:
        header_line = parsed_title or "Chapter"

    formatted_text = f"{header_line}\n\n" + "\n\n".join(story_paragraphs) + "\n" if published else ""
    return {
        "chapter": parsed_ch,
        "title": parsed_title,
        "header_line": header_line,
        "published": published,
        "paragraphs": story_paragraphs,
        "word_count": word_count,
        "prev_slug": prev_slug,
        "next_slug": next_slug,
        "formatted_text": formatted_text,
    }


def fetch_rentry_chapter(slug: str, expected_chapter: int | None = None, domains=RENTRY_DOMAINS) -> tuple[str | None, dict]:
    clean_slug = str(slug or "").strip().lstrip("/")
    last_err = None
    for base in domains:
        url = f"{base.rstrip('/')}/{clean_slug}"
        try:
            status, raw = _http_get_bytes(url, timeout=20)
            if status == 404:
                return url, {"chapter": expected_chapter, "published": False, "status": 404, "paragraphs": [], "word_count": 0}
            if status == 200 and raw:
                parsed = parse_rentry_chapter_html(raw.decode("utf-8", errors="replace"), expected_chapter=expected_chapter)
                parsed["status"] = 200
                parsed["url"] = url
                return url, parsed
        except Exception as err:
            last_err = err
    if last_err:
        print(f"[!] Warning fetching rentry slug '{clean_slug}': {last_err}", flush=True)
    return None, {"chapter": expected_chapter, "published": False, "status": -1, "paragraphs": [], "word_count": 0}


def get_hf_covered_chapters(repo_id: str = None, novel_name: str = SERIES_TITLE) -> set[int]:
    repo = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    encoded_novel = urllib.request.quote(novel_name)
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{encoded_novel}/db.json"
    try:
        from hf_uploader import _collect_longform_covered_chapters
    except Exception:
        _collect_longform_covered_chapters = None

    status, raw = _http_get_bytes(url, timeout=20)
    if status != 200 or not raw:
        return set()
    try:
        records = json.loads(raw.decode("utf-8"))
    except Exception:
        return set()
    if not isinstance(records, list):
        return set()

    real_records = []
    for r in records:
        if not isinstance(r, dict):
            continue
        role = str(r.get("role") or "").lower()
        orig = str(r.get("original_name") or "")
        if role == "status" or _IGNORED_RECORD_RE.search(orig):
            continue
        real_records.append(r)

    covered: set[int] = set()
    if _collect_longform_covered_chapters is not None:
        covered.update(c for c in _collect_longform_covered_chapters(real_records) if 1 <= c < MAX_PLAUSIBLE_CHAPTER)

    for r in real_records:
        role = str(r.get("role") or "").lower()
        orig = str(r.get("original_name") or "")
        if role not in ("chapter_audio", "audio", "chapter_zip") and not orig.lower().endswith((".opus", ".mp3", ".m4a", ".m4b")):
            continue
        for c in (r.get("chapters") or []):
            if str(c).isdigit():
                ch_n = int(c)
                if 1 <= ch_n < MAX_PLAUSIBLE_CHAPTER:
                    covered.add(ch_n)
        for m in re.finditer(r"Chapters?\s*0*(\d+)\s*(?:[-–—]\s*0*(\d+))?", orig, re.I):
            a = int(m.group(1))
            b = int(m.group(2)) if m.group(2) else a
            lo, hi = min(a, b), max(a, b)
            if 1 <= lo and hi < MAX_PLAUSIBLE_CHAPTER:
                covered.update(range(lo, hi + 1))
    return covered


def resolve_next_chapter(covered: set[int], floor_chapter: int = DEFAULT_FLOOR_CHAPTER) -> int:
    """Returns the next uncovered chapter starting at or above floor_chapter."""
    plausible = {int(c) for c in (covered or set()) if 1 <= int(c) < MAX_PLAUSIBLE_CHAPTER}
    max_real = max(plausible, default=floor_chapter - 1)
    ch = max(floor_chapter, max_real + 1)
    while ch in plausible:
        ch += 1
    return ch


def _safe_filename_part(text: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "", str(text or "")).strip()
    return re.sub(r"\s+", " ", cleaned)


def _parse_chapters_arg(chapters_spec: str) -> list[int]:
    out: list[int] = []
    for tok in str(chapters_spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s.strip()), int(b_s.strip())
            out.extend(range(min(a, b), max(a, b) + 1))
        elif tok.isdigit():
            out.append(int(tok))
    return sorted(set(out))


def collect_rentry_chapters(
    out_dir: str = "./chapters",
    start_chapter: int | None = None,
    explicit_chapters: list[int] | None = None,
    max_chapters: int = 20,
    suffix: str = RENTRY_SUFFIX,
    covered_chapters: set[int] | None = None,
    force: bool = False,
    domains=RENTRY_DOMAINS,
) -> dict:
    """
    Walks Rentry pages starting from `start_chapter` (or `explicit_chapters`) and writes
    each published uncovered chapter into `out_dir` starting with "Chapter - <N> - <Title>".
    """
    covered = set(covered_chapters or set())
    os.makedirs(out_dir, exist_ok=True)
    saved_files: list[str] = []
    saved_chapters: list[int] = []
    inspected: list[dict] = []

    if explicit_chapters:
        for ch_num in explicit_chapters:
            if not force and ch_num in covered:
                print(f"[→] Shadow Slave Chapter {ch_num} already on HF; skipping.", flush=True)
                inspected.append({"chapter": ch_num, "status": "already_covered"})
                continue
            slug = f"{ch_num}{suffix}"
            url, data = fetch_rentry_chapter(slug, expected_chapter=ch_num, domains=domains)
            if not data.get("published"):
                print(f"[i] /{slug} not published yet ({data.get('word_count', 0)} words).", flush=True)
                inspected.append({"chapter": ch_num, "slug": slug, "published": False, "url": url})
                continue
            title_part = _safe_filename_part(data.get("title") or "")
            fname = (
                f"{SERIES_TITLE} - Chapter {ch_num} - {title_part}.txt"
                if title_part
                else f"{SERIES_TITLE} - Chapter {ch_num}.txt"
            )
            dest = os.path.join(out_dir, fname)
            with open(dest, "w", encoding="utf-8") as fh:
                fh.write(data["formatted_text"])
            saved_files.append(dest)
            saved_chapters.append(ch_num)
            inspected.append({"chapter": ch_num, "slug": slug, "published": True, "title": data.get("title"), "words": data.get("word_count"), "file": dest})
        return {"saved_files": saved_files, "saved_chapters": saved_chapters, "inspected": inspected}

    cur_ch = start_chapter
    if cur_ch is None:
        cur_ch = resolve_next_chapter(covered)
    cur_slug = f"{cur_ch}{suffix}"

    steps = 0
    while steps < max(1, int(max_chapters)):
        if not force and cur_ch in covered:
            print(f"[→] Shadow Slave Chapter {cur_ch} already on HF; advancing to {cur_ch + 1}.", flush=True)
            cur_ch += 1
            cur_slug = f"{cur_ch}{suffix}"
            steps += 1
            continue

        url, data = fetch_rentry_chapter(cur_slug, expected_chapter=cur_ch, domains=domains)
        if not data.get("published"):
            print(f"[i] /{cur_slug} not published yet ({data.get('word_count', 0)} words); stopping walk.", flush=True)
            inspected.append({"chapter": cur_ch, "slug": cur_slug, "published": False, "url": url})
            break

        resolved_ch = data.get("chapter") or cur_ch
        if not force and resolved_ch in covered:
            print(f"[→] Shadow Slave Chapter {resolved_ch} already on HF; advancing.", flush=True)
            cur_ch = resolved_ch + 1
            cur_slug = data.get("next_slug") or f"{cur_ch}{suffix}"
            steps += 1
            continue

        title_part = _safe_filename_part(data.get("title") or "")
        fname = (
            f"{SERIES_TITLE} - Chapter {resolved_ch} - {title_part}.txt"
            if title_part
            else f"{SERIES_TITLE} - Chapter {resolved_ch}.txt"
        )
        dest = os.path.join(out_dir, fname)
        with open(dest, "w", encoding="utf-8") as fh:
            fh.write(data["formatted_text"])
        saved_files.append(dest)
        saved_chapters.append(resolved_ch)
        inspected.append({
            "chapter": resolved_ch,
            "slug": cur_slug,
            "published": True,
            "title": data.get("title"),
            "words": data.get("word_count"),
            "file": dest,
            "next_slug": data.get("next_slug"),
        })
        print(f"[✓] Extracted /{cur_slug}: {data.get('header_line')} ({data.get('word_count')} words) -> {dest}", flush=True)

        next_slug = data.get("next_slug")
        cur_ch = resolved_ch + 1
        cur_slug = next_slug or f"{cur_ch}{suffix}"
        steps += 1

    return {"saved_files": saved_files, "saved_chapters": saved_chapters, "inspected": inspected}


def _clean_stale_pending_chapters(chapters_dir: str):
    if not os.path.isdir(chapters_dir):
        return
    for name in os.listdir(chapters_dir):
        full = os.path.join(chapters_dir, name)
        if os.path.isfile(full) and name.lower().endswith(".txt"):
            try:
                os.remove(full)
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description="Exclusive Shadow Slave Rentry chapter fetcher & audiobook uploader.")
    parser.add_argument("--chapters-dir", default="./chapters", help="Output directory for pending chapter .txt files.")
    parser.add_argument("--start-chapter", type=int, default=None, help="Explicit chapter number to start checking (default: max HF + 1).")
    parser.add_argument("--chapters", default="", help="Optional explicit chapter list/range (e.g. '3263' or '3263-3265').")
    parser.add_argument("--max-chapters", type=int, default=20, help="Max sequential chapters to fetch per run (default: 20).")
    parser.add_argument("--force", action="store_true", help="Re-fetch/process even if chapter already exists on HF.")
    parser.add_argument("--check-only", action="store_true", help="Only inspect HF coverage & Rentry next chapter availability cleanly.")
    parser.add_argument("--extract-only", action="store_true", help="Download metadata and write chapter .txt files without TTS/upload.")
    parser.add_argument("--skip-metadata", action="store_true", help="Skip downloading GDrive metadata assets.")
    parser.add_argument("--upload-target", default="hf", choices=["hf", "telegram", "none"], help="Upload destination.")
    parser.add_argument("--chapters-per-zip", type=int, default=50, help="Multi-chapter ZIP size when 2+ chapters are processed.")
    parser.add_argument("--upload-telegram", action="store_true", help="Also upload bundles to Telegram.")
    parser.add_argument("--no-sync", action="store_true", help="Skip triggering NovelsStream sync after upload.")
    parser.add_argument("--github-output", action="store_true", help="Write `has_chapters` & `chapters` to $GITHUB_OUTPUT.")
    args = parser.parse_args()

    covered = get_hf_covered_chapters()
    explicit = _parse_chapters_arg(args.chapters) if args.chapters.strip() else None
    next_ch = args.start_chapter if args.start_chapter is not None else resolve_next_chapter(covered)

    if args.check_only:
        probe_list = explicit or [next_ch]
        results = []
        for ch_n in probe_list:
            if not args.force and ch_n in covered:
                results.append({"chapter": ch_n, "slug": f"{ch_n}{RENTRY_SUFFIX}", "published": False, "already_on_hf": True})
                continue
            url, data = fetch_rentry_chapter(f"{ch_n}{RENTRY_SUFFIX}", expected_chapter=ch_n)
            results.append({
                "chapter": ch_n,
                "slug": f"{ch_n}{RENTRY_SUFFIX}",
                "published": bool(data.get("published")),
                "title": data.get("title") or "",
                "words": int(data.get("word_count") or 0),
                "url": url,
                "already_on_hf": ch_n in covered,
            })
        has_new = any(r["published"] for r in results)
        summary = {"hf_max_chapter": max(covered) if covered else None, "next_chapter": next_ch, "has_new": has_new, "probes": results}
        print(json.dumps(summary, indent=2), flush=True)
        gh_out = os.environ.get("GITHUB_OUTPUT")
        if args.github_output and gh_out:
            with open(gh_out, "a", encoding="utf-8") as fh:
                fh.write(f"has_chapters={'true' if has_new else 'false'}\n")
                fh.write(f"next_chapter={next_ch}\n")
        return

    if not args.skip_metadata:
        fetch_shadow_slave_metadata()

    if not args.extract_only:
        _clean_stale_pending_chapters(args.chapters_dir)

    res = collect_rentry_chapters(
        out_dir=args.chapters_dir,
        start_chapter=next_ch if not explicit else None,
        explicit_chapters=explicit,
        max_chapters=args.max_chapters,
        covered_chapters=covered,
        force=args.force,
    )

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if args.github_output and gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"has_chapters={'true' if res['saved_chapters'] else 'false'}\n")
            fh.write(f"chapters={','.join(str(c) for c in res['saved_chapters'])}\n")

    if not res["saved_files"]:
        print("[i] No new published Shadow Slave chapters to synthesize.", flush=True)
        return

    if args.extract_only:
        print(f"[✓] Extracted {len(res['saved_files'])} Shadow Slave chapter(s): {res['saved_chapters']}", flush=True)
        return

    gen_cmd = [
        sys.executable,
        "-u",
        "generate_and_upload.py",
        "-i",
        args.chapters_dir,
        "--series-title",
        SERIES_TITLE,
        "--upload-target",
        args.upload_target,
        "--chapters-per-zip",
        str(args.chapters_per_zip),
        "--no-sync",
    ]
    if args.upload_telegram:
        gen_cmd.append("--upload-telegram")
    if args.force:
        gen_cmd.append("--force-tts")

    print(f"[▶] Running audiobook synthesis & upload: {' '.join(gen_cmd)}", flush=True)
    subprocess.run(gen_cmd, check=True)

    if not args.no_sync and args.upload_target == "hf" and os.getenv("NOVELS_STREAM_API_KEY"):
        sync_cmd = [
            sys.executable,
            "-u",
            "trigger_novels_stream_sync.py",
            "--novels",
            "shadow-slave",
            "--operations",
            "new_chapter_detect",
            "audiobook_metadata",
            "audiobook_resources",
            "chapter_content",
            "covers",
            "novel_metadata",
            "--per-novel",
            "--split-operations",
            "--stall-timeout",
            "120",
            "--sync-fallback",
        ]
        print(f"[▶] Triggering NovelsStream sync: {' '.join(sync_cmd)}", flush=True)
        subprocess.run(sync_cmd, check=True)


if __name__ == "__main__":
    main()
