#!/usr/bin/env python3
"""
novel_info_manager.py
Fetches and parses novel metadata from remote GDrive worker (novelInfo.txt)
or local fallback, merging static novel information with dynamic chapter numbers & titles.
"""

import os
import json
import urllib.request
import urllib.parse
import re

import os
import json
import urllib.request
import urllib.parse
import re

DEFAULT_GDRIVE_URL = "https://gdrive-index-worker.cloud-dl.workers.dev/Novels"
_REMOTE_FOLDERS_CACHE = {}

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
    return re.sub(r'[^a-z0-9]', '', str(name).lower())

def fetch_remote_folders(base_url: str = None) -> dict:
    """
    Queries GDrive worker root index to discover exact folder names.
    Returns: {normalized_name: exact_name}
    """
    global _REMOTE_FOLDERS_CACHE
    base = base_url or get_default_gdrive_url()
    if base in _REMOTE_FOLDERS_CACHE:
        return _REMOTE_FOLDERS_CACHE[base]

    folders = {}
    try:
        req = urllib.request.Request(base, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("files", data.get("items", data.get("data", [])))
        for item in items:
            name = item.get("name", "").strip()
            if name:
                norm = normalize_novel_name(name)
                folders[norm] = name
    except Exception as e:
        # Fallback to standard known mappings if offline or timeout
        known = [
            "Reverend Insanity",
            "Shadow Slave",
            "The Author's POV",
            "A Wimp's Strategy Guide to Conquer the Tower",
            "The Nameless Extra I Proofread This World"
        ]
        for k in known:
            folders[normalize_novel_name(k)] = k

    _REMOTE_FOLDERS_CACHE[base] = folders
    return folders

def resolve_remote_series_folder(series_name: str, base_url: str = None) -> str:
    """
    Resolves the exact remote folder name on GDrive Cloudflare Worker.
    """
    if not series_name:
        return ""
    norm = normalize_novel_name(series_name)
    folders = fetch_remote_folders(base_url)
    if norm in folders:
        return folders[norm]
    # Check partial matching
    for f_norm, f_exact in folders.items():
        if norm in f_norm or f_norm in norm:
            return f_exact
    return series_name.strip()

def fetch_remote_novel_asset(series_name: str, asset_filename: str, dest_path: str = None, base_url: str = None) -> str | None:
    """
    Downloads an asset (e.g. 'thumb_bg.png', 'cover.jpg') for series_name from GDrive worker.
    Saves to dest_path (or novel/<series>_<asset_filename>). Returns path if successful.
    """
    if not series_name or not asset_filename:
        return None

    base = base_url or get_default_gdrive_url()
    folder = resolve_remote_series_folder(series_name, base)
    
    # Try alternate extensions if primary fails
    cands = [asset_filename]
    name_root, ext = os.path.splitext(asset_filename)
    if ext.lower() in [".jpg", ".jpeg", ".png"]:
        for alt_ext in [".png", ".jpg", ".jpeg"]:
            if alt_ext != ext.lower():
                cands.append(f"{name_root}{alt_ext}")

    for cand_name in cands:
        encoded_folder = urllib.parse.quote(folder)
        encoded_file = urllib.parse.quote(cand_name)
        url = f"{base}/{encoded_folder}/{encoded_file}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
                if len(data) > 500:  # Valid non-empty asset
                    if not dest_path:
                        target_dir = os.path.abspath("./novel")
                        os.makedirs(target_dir, exist_ok=True)
                        dest_path = os.path.join(target_dir, f"{folder}_{cand_name}")
                    else:
                        os.makedirs(os.path.dirname(os.path.abspath(dest_path)) or ".", exist_ok=True)
                    with open(dest_path, "wb") as f:
                        f.write(data)
                    print(f"[✓] Downloaded remote GDrive asset '{cand_name}' for '{folder}' -> {dest_path} ({len(data)//1024} KB)")
                    return dest_path
        except Exception:
            continue

    return None

def ensure_novel_assets(series_name: str, target_dir: str = "./novel", base_url: str = None) -> dict:
    """
    Ensures local availability of novel cover art and thumbnail background.
    Checks local files first; if missing, fetches directly from GDrive index worker.
    Returns: {"cover": path_or_none, "thumb_bg": path_or_none}
    """
    base = base_url or get_default_gdrive_url()
    folder = resolve_remote_series_folder(series_name, base)
    os.makedirs(target_dir, exist_ok=True)

    # 1. Resolve Cover Image
    cover_path = None
    cover_cands = [
        os.path.join(target_dir, f"{folder}_cover.jpg"),
        os.path.join(target_dir, f"{folder}_cover.png"),
        os.path.join(target_dir, f"{series_name}_cover.jpg"),
        os.path.join(target_dir, f"{series_name}_cover.png"),
        os.path.join(target_dir, "cover.jpg"),
        os.path.join(target_dir, "cover.png"),
        f"{series_name}_cover.jpg",
        "cover.jpg"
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
        os.path.join(target_dir, f"{series_name}_thumb_bg.png"),
        os.path.join(target_dir, f"{series_name}_thumb_bg.jpg"),
        os.path.join(target_dir, "thumb_bg.png"),
        os.path.join(target_dir, "thumb_bg.jpg"),
        f"{series_name}_thumb_bg.png",
        "thumb_bg.png"
    ]
    for b in bg_cands:
        if os.path.exists(b) and os.path.getsize(b) > 500:
            thumb_bg_path = os.path.abspath(b)
            break

    if not thumb_bg_path:
        dest = os.path.join(target_dir, f"{folder}_thumb_bg.png")
        thumb_bg_path = fetch_remote_novel_asset(series_name, "thumb_bg.png", dest_path=dest, base_url=base)

    return {
        "cover": cover_path,
        "thumb_bg": thumb_bg_path
    }

def parse_novel_info_text(content: str) -> dict:
    """
    Parses novelInfo.txt content supporting Key: Value, Key = Value, or JSON.
    """
    content = content.strip()
    if not content:
        return {}

    # Try JSON first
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

        # Match Key: Value or Key = Value
        m = re.match(r"^([^:=]+)[:=]\s*(.*)$", line)
        if m:
            key = m.group(1).strip().lower()
            val = m.group(2).strip()
            info[key] = val

    return info

def fetch_remote_novel_info(series_name: str, base_url: str = None) -> dict:
    """
    Fetches novelInfo.txt from GDrive worker index for a given series.
    """
    base = base_url or get_default_gdrive_url()
    folder = resolve_remote_series_folder(series_name, base)
    encoded_series = urllib.parse.quote(folder)
    url = f"{base}/{encoded_series}/novelInfo.txt"

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            text = resp.read().decode("utf-8")
            return parse_novel_info_text(text)
    except Exception:
        # File may not be uploaded yet or 404
        return {}

def get_novel_info(series_name: str, chapter_num=None, chapter_title=None, base_url: str = DEFAULT_GDRIVE_URL) -> dict:
    """
    Resolves complete novel info dictionary combining:
    1. Remote GDrive novelInfo.txt (if available)
    2. Local novelInfo.txt or novel/<series>_info.txt (if available)
    3. Safe defaults
    4. Dynamic current chapter number and title
    """
    info = {}

    # 1. Check local files
    local_candidates = [
        f"novel/{series_name}/novelInfo.txt",
        f"novel/{series_name}_info.txt",
        "novelInfo.txt"
    ]
    for path in local_candidates:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
                    info.update(parse_novel_info_text(f.read()))
                break
            except Exception:
                pass

    # 2. Check remote GDrive if fields missing
    if not info or len(info) < 2:
        remote_info = fetch_remote_novel_info(series_name, base_url)
        if remote_info:
            info.update(remote_info)

    # 3. Apply standard fallbacks for any missing fields
    final_info = {
        "series": info.get("series") or info.get("title") or series_name,
        "author": info.get("author") or "Guiltythree",
        "genre": info.get("genre") or "Dark Fantasy • Progression",
        "status": info.get("status") or "Ongoing • Daily Serial",
    }

    # Add any extra custom fields the user specified in novelInfo.txt
    for k, v in info.items():
        if k not in ["series", "title", "author", "genre", "status", "chapter", "chapter_title"]:
            final_info[k] = v

    # 4. Dynamic Chapter Fields (never hardcoded in novelInfo.txt)
    if chapter_num is not None:
        final_info["chapter"] = f"Chapter {chapter_num}"
    if chapter_title:
        final_info["chapter_title"] = chapter_title

    return final_info

if __name__ == "__main__":
    print("Testing novel_info_manager with sample text:")
    sample = """
    Series: Shadow Slave
    Author: Guiltythree
    Genre: Dark Fantasy • Progression • Mystery
    Status: Ongoing • Daily Serial
    Arc: Volume 8 • The Tomb of Ariel
    """
    parsed = parse_novel_info_text(sample)
    print("Parsed Static Info:", json.dumps(parsed, indent=2))

    full = get_novel_info("Shadow Slave", chapter_num=3224, chapter_title="First Thunder")
    print("\nFull Merged Info (Static + Dynamic Chapter):", json.dumps(full, indent=2))
