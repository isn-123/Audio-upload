#!/usr/bin/env python3
"""
novel_info_manager.py
Fetches and parses novel metadata, fonts, and visual assets from remote GDrive worker
(supporting both legacy flat novel folders and hierarchical Chapters/Metadata/Audio folders)
or local fallback, merging static novel information with dynamic chapter numbers & titles.
"""

import json
import os
import re
import urllib.parse
import urllib.request

DEFAULT_GDRIVE_URL = "https://gdrive-index-worker.cloud-dl.workers.dev/Novels"
_REMOTE_FOLDERS_CACHE = {}
_REMOTE_STRUCTURE_CACHE = {}

KNOWN_NOVEL_METADATA = {
    "shadowslave": {
        "series": "Shadow Slave",
        "author": "Guiltythree",
        "genre": "Dark Fantasy • Progression",
        "status": "Ongoing • Daily Serial",
    },
    "lordofthemysteries": {
        "series": "Lord of the Mysteries",
        "author": "Cuttlefish That Loves Diving",
        "genre": "Steampunk • Eldritch Mystery • Progression",
        "status": "Completed • 1432 Chapters",
    },
    "reverendinsanity": {
        "series": "Reverend Insanity",
        "author": "Gu Zhen Ren",
        "genre": "Dark Fantasy • Xianxia • Cultivation",
        "status": "Hiatus • 2334 Chapters",
    },
    "theauthorspov": {
        "series": "The Author's POV",
        "author": "Entrail_JI",
        "genre": "Fantasy • Transmigration",
        "status": "Completed • 862 Chapters",
    },
    "thenamelessextraiproofreadthisworld": {
        "series": "The Nameless Extra I Proofread This World",
        "author": "Unknown Author",
        "genre": "Fantasy • Transmigration",
        "status": "Ongoing",
    },
}


def get_default_gdrive_url() -> str:
    """Retrieves the GDrive index URL from environment or config.json."""
    url = os.environ.get("GDRIVE_NOVELS_URL")
    if not url and os.path.exists("config.json"):
        try:
            with open("config.json", "r", encoding="utf-8") as f:
                cfg = json.load(f)
                url = cfg.get("gdrive_novels_url")
        except Exception:
            pass
    return (url or DEFAULT_GDRIVE_URL).rstrip("/")


def normalize_novel_name(name: str) -> str:
    """Normalizes a novel name for case/space-insensitive matching."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_gdrive_folder(item: dict) -> bool:
    """Returns True if a GDrive worker JSON entry represents a folder."""
    if not isinstance(item, dict):
        return False
    itype = (item.get("type") or "").lower()
    if itype == "folder":
        return True
    mime = (item.get("mimeType") or "").lower()
    if mime == "application/vnd.google-apps.folder":
        return True
    if not item.get("download") and item.get("size") is None and item.get("id"):
        name = item.get("name", "")
        if not re.search(r"\.[a-z0-9]{1,6}$", name, re.I):
            return True
    return False


def _fetch_gdrive_json(url: str, timeout: int = 15) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_remote_folders(base_url: str = None) -> dict:
    """
    Queries GDrive worker root index to discover exact folder names.
    Returns: {normalized_name: exact_name}
    """
    global _REMOTE_FOLDERS_CACHE
    base = (base_url or get_default_gdrive_url()).rstrip("/")
    if base in _REMOTE_FOLDERS_CACHE:
        return _REMOTE_FOLDERS_CACHE[base]

    folders = {}
    try:
        data = _fetch_gdrive_json(base, timeout=12)
        items = data.get("files", data.get("items", data.get("data", [])))
        for item in items:
            name = item.get("name", "").strip()
            if name:
                norm = normalize_novel_name(name)
                folders[norm] = name
    except Exception:
        known = [
            "Reverend Insanity",
            "Shadow Slave",
            "Lord of the Mysteries",
            "The Author's POV",
            "A Wimp's Strategy Guide to Conquer the Tower",
            "The Nameless Extra I Proofread This World",
        ]
        for k in known:
            folders[normalize_novel_name(k)] = k

    _REMOTE_FOLDERS_CACHE[base] = folders
    return folders


def resolve_remote_series_folder(series_name: str, base_url: str = None) -> str:
    """Resolves the exact remote folder name on GDrive Cloudflare Worker."""
    if not series_name:
        return ""
    norm = normalize_novel_name(series_name)
    folders = fetch_remote_folders(base_url)
    if norm in folders:
        return folders[norm]
    for f_norm, f_exact in folders.items():
        if norm in f_norm or f_norm in norm:
            return f_exact
    return series_name.strip()


def _gdrive_item_url(item: dict) -> str:
    if item.get("download"):
        return item["download"]
    if item.get("id"):
        return f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={item['id']}"
    return ""


def _gdrive_folder_url(item: dict) -> str:
    if item.get("url"):
        return item["url"]
    if item.get("id"):
        return f"https://gdrive-index-worker.cloud-dl.workers.dev/?id={item['id']}"
    return ""


def fetch_remote_novel_structure(series_name: str, base_url: str = None) -> dict:
    """
    Inspects a remote novel folder on GDrive supporting both:
    - Hierarchical structure: Metadata/, Chapters/, Audio/|Audios/
    - Legacy flat structure: files directly inside /<Novel>/
    Returns dict with resolved URLs/items for metadata, fonts, cover, thumb_bg, info, chapters, audio.
    """
    base = (base_url or get_default_gdrive_url()).rstrip("/")
    folder = resolve_remote_series_folder(series_name, base)
    cache_key = (base, folder)
    if cache_key in _REMOTE_STRUCTURE_CACHE:
        return _REMOTE_STRUCTURE_CACHE[cache_key]

    result = {
        "folder": folder,
        "structure": "flat",
        "top_items": [],
        "metadata_items": [],
        "chapters_items": [],
        "audio_items": [],
        "cover_item": None,
        "thumb_bg_item": None,
        "info_item": None,
        "font_items": [],
    }
    if not folder:
        return result

    try:
        top_url = base if "?id=" in base else f"{base}/{urllib.parse.quote(folder)}"
        if "?id=" in base:
            top_data = _fetch_gdrive_json(base, timeout=12)
            match_item = next(
                (x for x in top_data.get("items", []) if normalize_novel_name(x.get("name", "")) == normalize_novel_name(folder)),
                None,
            )
            if not match_item:
                return result
            top_url = _gdrive_folder_url(match_item)
        data = _fetch_gdrive_json(top_url, timeout=15)
        items = data.get("items", [])
        result["top_items"] = items

        subfolders = {}
        for item in items:
            if is_gdrive_folder(item):
                subfolders[item.get("name", "").strip().lower()] = item

        meta_folder = subfolders.get("metadata")
        chap_folder = subfolders.get("chapters") or subfolders.get("chapter")
        audio_folder = subfolders.get("audio") or subfolders.get("audios")

        if meta_folder or chap_folder or audio_folder:
            result["structure"] = "structured"

        def _scan_meta(meta_list):
            for it in meta_list:
                if is_gdrive_folder(it):
                    continue
                n_low = it.get("name", "").strip().lower()
                if (n_low.startswith("cover") or "cover" in n_low) and n_low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    if result["cover_item"] is None:
                        result["cover_item"] = it
                elif ("thumb_bg" in n_low or "thumbnail_bg" in n_low or "poster" in n_low) and n_low.endswith((".jpg", ".jpeg", ".png", ".webp")):
                    if result["thumb_bg_item"] is None:
                        result["thumb_bg_item"] = it
                elif n_low == "novelinfo.txt" or n_low.endswith("_info.txt"):
                    if result["info_item"] is None:
                        result["info_item"] = it
                elif n_low.endswith((".otf", ".ttf")):
                    result["font_items"].append(it)

        # Scan top-level files first, then Metadata/ (Metadata takes precedence if populated)
        if meta_folder:
            meta_url = _gdrive_folder_url(meta_folder)
            if meta_url:
                try:
                    m_items = _fetch_gdrive_json(meta_url, timeout=15).get("items", [])
                    result["metadata_items"] = m_items
                    _scan_meta(m_items)
                except Exception:
                    pass
        _scan_meta(items)

        if chap_folder:
            chap_url = _gdrive_folder_url(chap_folder)
            if chap_url:
                try:
                    result["chapters_items"] = _fetch_gdrive_json(chap_url, timeout=20).get("items", [])
                except Exception:
                    pass

        if audio_folder:
            aud_url = _gdrive_folder_url(audio_folder)
            if aud_url:
                try:
                    result["audio_items"] = _fetch_gdrive_json(aud_url, timeout=20).get("items", [])
                except Exception:
                    pass

        _REMOTE_STRUCTURE_CACHE[cache_key] = result
    except Exception:
        pass
    return result


def fetch_remote_novel_asset(series_name: str, asset_filename: str, dest_path: str = None, base_url: str = None) -> str | None:
    """
    Downloads an asset (e.g. 'thumb_bg.png', 'cover.jpg', 'Shadow Slave.otf') for series_name
    from GDrive worker, supporting both Metadata/ subfolders and legacy flat folders.
    """
    if not series_name or not asset_filename:
        return None

    base = (base_url or get_default_gdrive_url()).rstrip("/")
    folder = resolve_remote_series_folder(series_name, base)
    name_root, ext = os.path.splitext(asset_filename)
    cands = [asset_filename]
    if ext.lower() in [".jpg", ".jpeg", ".png", ".webp"]:
        for alt_ext in [".webp", ".png", ".jpg", ".jpeg"]:
            if alt_ext != ext.lower():
                cands.append(f"{name_root}{alt_ext}")

    # 1. Try structured Metadata/ discovery first
    struct_info = fetch_remote_novel_structure(series_name, base)
    candidate_items = list(struct_info.get("metadata_items", [])) + list(struct_info.get("top_items", []))
    matched_item = None
    for cand_name in cands:
        cand_low = cand_name.lower()
        for it in candidate_items:
            if it.get("name", "").strip().lower() == cand_low:
                matched_item = it
                break
        if matched_item:
            break

    urls_to_try = []
    if matched_item and _gdrive_item_url(matched_item):
        urls_to_try.append((matched_item.get("name", asset_filename), _gdrive_item_url(matched_item)))

    encoded_folder = urllib.parse.quote(folder)
    for cand_name in cands:
        encoded_file = urllib.parse.quote(cand_name)
        urls_to_try.append((cand_name, f"{base}/{encoded_folder}/Metadata/{encoded_file}"))
        urls_to_try.append((cand_name, f"{base}/{encoded_folder}/{encoded_file}"))

    for cand_name, url in urls_to_try:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                if len(data) > 256:
                    target = dest_path
                    if not target:
                        target_dir = os.path.abspath("./novel")
                        os.makedirs(target_dir, exist_ok=True)
                        target = os.path.join(target_dir, f"{folder}_{cand_name}")
                    else:
                        os.makedirs(os.path.dirname(os.path.abspath(target)) or ".", exist_ok=True)
                    with open(target, "wb") as f:
                        f.write(data)
                    print(f"[✓] Downloaded remote GDrive asset '{cand_name}' for '{folder}' -> {target} ({len(data)//1024} KB)")
                    return target
        except Exception:
            continue

    return None


def ensure_novel_font(series_name: str, target_dir: str = "./fonts", base_url: str = None) -> str | None:
    """
    Resolves and caches a novel's custom .otf/.ttf font locally (checking ./fonts, ./novel, and GDrive Metadata/).
    """
    if not series_name:
        return None
    norm_series = normalize_novel_name(series_name)
    search_dirs = [os.path.abspath(target_dir), os.path.abspath("./fonts"), os.path.abspath("./novel")]

    for d in search_dirs:
        if not os.path.isdir(d):
            continue
        for fname in sorted(os.listdir(d)):
            if not fname.lower().endswith((".otf", ".ttf")):
                continue
            stem_norm = normalize_novel_name(os.path.splitext(fname)[0])
            if stem_norm == norm_series or (norm_series and (norm_series in stem_norm or stem_norm in norm_series)):
                full = os.path.join(d, fname)
                if os.path.getsize(full) > 1024:
                    return full

    # Fetch from GDrive Metadata/
    struct_info = fetch_remote_novel_structure(series_name, base_url)
    for f_item in struct_info.get("font_items", []):
        fname = f_item.get("name", "").strip()
        dl_url = _gdrive_item_url(f_item)
        if not fname or not dl_url:
            continue
        os.makedirs(target_dir, exist_ok=True)
        dest = os.path.join(os.path.abspath(target_dir), fname)
        try:
            req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if len(data) > 1024:
                with open(dest, "wb") as f:
                    f.write(data)
                print(f"[✓] Cached novel font '{fname}' -> {dest}")
                return dest
        except Exception:
            pass

    return None


def ensure_novel_assets(series_name: str, target_dir: str = "./novel", base_url: str = None) -> dict:
    """
    Ensures local availability of novel cover art, thumbnail background, and custom font.
    Checks local files first; if missing, fetches directly from GDrive index worker (Metadata/ or flat).
    Returns: {"cover": path_or_none, "thumb_bg": path_or_none, "font": path_or_none}
    """
    base = (base_url or get_default_gdrive_url()).rstrip("/")
    folder = resolve_remote_series_folder(series_name, base)
    os.makedirs(target_dir, exist_ok=True)

    # 1. Resolve Cover Image
    cover_path = None
    cover_cands = [
        os.path.join(target_dir, f"{folder}_cover.webp"),
        os.path.join(target_dir, f"{folder}_cover.jpg"),
        os.path.join(target_dir, f"{folder}_cover.png"),
        os.path.join(target_dir, f"{series_name}_cover.webp"),
        os.path.join(target_dir, f"{series_name}_cover.jpg"),
        os.path.join(target_dir, f"{series_name}_cover.png"),
        os.path.join(target_dir, f"{folder}_cover_base.jpg"),
        os.path.join(target_dir, f"{series_name}_cover_base.jpg"),
        os.path.join(target_dir, "cover.webp"),
        os.path.join(target_dir, "cover.jpg"),
        os.path.join(target_dir, "cover.png"),
        f"{series_name}_cover.jpg",
        "cover.jpg",
    ]
    for c in cover_cands:
        if os.path.exists(c) and os.path.getsize(c) > 500:
            cover_path = os.path.abspath(c)
            break

    if not cover_path:
        dest = os.path.join(target_dir, f"{folder}_cover.jpg")
        cover_path = fetch_remote_novel_asset(series_name, "cover.jpg", dest_path=dest, base_url=base)

    # 2. Resolve Thumbnail Background (Landscape 16:9 Artwork)
    thumb_bg_path = None
    bg_cands = [
        os.path.join(target_dir, f"{folder}_thumb_bg.png"),
        os.path.join(target_dir, f"{folder}_thumb_bg.jpg"),
        os.path.join(target_dir, f"{folder}_thumb_bg.webp"),
        os.path.join(target_dir, f"{series_name}_thumb_bg.png"),
        os.path.join(target_dir, f"{series_name}_thumb_bg.jpg"),
        os.path.join(target_dir, f"{series_name}_thumb_bg.webp"),
        os.path.join(target_dir, "thumb_bg.png"),
        os.path.join(target_dir, "thumb_bg.jpg"),
        f"{series_name}_thumb_bg.png",
        "thumb_bg.png",
    ]
    for b in bg_cands:
        if os.path.exists(b) and os.path.getsize(b) > 500:
            thumb_bg_path = os.path.abspath(b)
            break

    if not thumb_bg_path:
        dest = os.path.join(target_dir, f"{folder}_thumb_bg.png")
        thumb_bg_path = fetch_remote_novel_asset(series_name, "thumb_bg.png", dest_path=dest, base_url=base)

    # 3. Resolve Novel Custom Font
    font_path = ensure_novel_font(series_name, base_url=base)

    return {
        "cover": cover_path,
        "thumb_bg": thumb_bg_path,
        "font": font_path,
    }


def parse_novel_info_text(content: str) -> dict:
    """Parses novelInfo.txt content supporting Key: Value, Key = Value, or JSON."""
    content = content.strip()
    if not content:
        return {}

    if content.startswith("{") and content.endswith("}"):
        try:
            return json.loads(content)
        except Exception:
            pass

    info = {}
    for line in content.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([^:=]+)[:=]\s*(.*)$", line)
        if m:
            key = m.group(1).strip().lower()
            val = m.group(2).strip()
            info[key] = val

    return info


def fetch_remote_novel_info(series_name: str, base_url: str = None) -> dict:
    """Fetches novelInfo.txt from GDrive worker index (Metadata/ or flat novel folder)."""
    base = (base_url or get_default_gdrive_url()).rstrip("/")
    struct_info = fetch_remote_novel_structure(series_name, base)
    info_item = struct_info.get("info_item")
    if info_item and _gdrive_item_url(info_item):
        try:
            req = urllib.request.Request(_gdrive_item_url(info_item), headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                return parse_novel_info_text(resp.read().decode("utf-8"))
        except Exception:
            pass

    folder = resolve_remote_series_folder(series_name, base)
    encoded_series = urllib.parse.quote(folder)
    for suffix in ("Metadata/novelInfo.txt", "novelInfo.txt"):
        url = f"{base}/{encoded_series}/{suffix}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                return parse_novel_info_text(resp.read().decode("utf-8"))
        except Exception:
            continue
    return {}


def get_novel_info(series_name: str, chapter_num=None, chapter_title=None, base_url: str = DEFAULT_GDRIVE_URL) -> dict:
    """
    Resolves complete novel info dictionary combining:
    1. Remote GDrive novelInfo.txt (Metadata/ or flat)
    2. Local novelInfo.txt or novel/<series>_info.txt
    3. Known series metadata / neutral fallback (never misattributing author)
    4. Dynamic current chapter number and title
    """
    info = {}

    local_candidates = [
        f"novel/{series_name}/novelInfo.txt",
        f"novel/{series_name}_info.txt",
        "novelInfo.txt",
    ]
    for path in local_candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    info.update(parse_novel_info_text(f.read()))
                break
            except Exception:
                pass

    if not info or len(info) < 2:
        remote_info = fetch_remote_novel_info(series_name, base_url)
        if remote_info:
            info.update(remote_info)

    known_defaults = KNOWN_NOVEL_METADATA.get(normalize_novel_name(series_name), {})
    final_info = {
        "series": info.get("series") or info.get("title") or known_defaults.get("series") or series_name,
        "author": info.get("author") or known_defaults.get("author") or "Unknown Author",
        "genre": info.get("genre") or known_defaults.get("genre") or "Web Novel • Audiobook",
        "status": info.get("status") or known_defaults.get("status") or "Ongoing",
    }

    for k, v in info.items():
        if k not in ["series", "title", "author", "genre", "status", "chapter", "chapter_title"]:
            final_info[k] = v

    if chapter_num is not None:
        final_info["chapter"] = f"Chapter {chapter_num}"
    if chapter_title:
        final_info["chapter_title"] = chapter_title

    return final_info


if __name__ == "__main__":
    print("Testing novel_info_manager:")
    for n in ("Shadow Slave", "Lord of the Mysteries", "Reverend Insanity"):
        print(n, "->", json.dumps(get_novel_info(n), ensure_ascii=False))
