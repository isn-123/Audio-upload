#!/usr/bin/env python3
"""
Advanced Multi-Novel Chapter Extractor & Flexible Batch Selector
- Supports multiple novel archives in ./novel/ simultaneously.
- Auto-extracts cover art from inside novel ZIP archives.
- Supports flexible chapter selection: e.g. "3, 8, 13" or "1-5, 10, 20-22" or automatic schedule.
- Tracks independent chapter state per novel in state.json.
- Integrates with missed_ch/ priority queue.
"""

import os
import sys
import re
import json
import time
import zipfile
import shutil
import argparse
import http.client
import urllib.request
import urllib.error
try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

CONFIG_FILE = 'config.json'
STATE_FILE = 'state.json'
NOVEL_DIR = os.path.abspath('./novel')
CHAPTERS_DIR = os.path.abspath('./chapters')
COMPLETED_DIR = os.path.join(CHAPTERS_DIR, 'completed')
MISSED_DIR = os.path.abspath('./missed_ch')
MISSED_COMPLETED_DIR = os.path.join(MISSED_DIR, 'completed')

def get_gdrive_url():
    """Retrieves the GDrive index URL from environment or config.json."""
    url = os.environ.get("GDRIVE_NOVELS_URL")
    if not url and os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                url = cfg.get("gdrive_novels_url")
        except Exception:
            pass
    return url or "https://gdrive-index-worker.cloud-dl.workers.dev/Novels"

def _is_gdrive_folder(item):
    if not isinstance(item, dict):
        return False
    if (item.get('type') or '').lower() == 'folder':
        return True
    if (item.get('mimeType') or '').lower() == 'application/vnd.google-apps.folder':
        return True
    if not item.get('download') and item.get('size') is None and item.get('id'):
        name = item.get('name', '')
        if not re.search(r'\.[a-z0-9]{1,6}$', name, re.I):
            return True
    return False


def _decode_escaped_unicode(text: str) -> str:
    if not text:
        return ''
    return re.sub(r'#U([0-9a-fA-F]{4})', lambda m: chr(int(m.group(1), 16)), text)


def _fetch_gdrive_folder_json(folder_url_or_id, timeout=25, retries=5):
    url = folder_url_or_id
    if not str(url).startswith('http'):
        url = f"https://gdrive-index-worker.cloud-dl.workers.dev/?id={folder_url_or_id}"
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
    last_err = None
    for attempt in range(max(1, retries)):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code not in (408, 429, 500, 502, 503, 504) or attempt >= retries - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            last_err = e
            if attempt >= retries - 1:
                raise
        time.sleep(min(12.0, 1.5 * (2 ** attempt)))
    raise last_err


def fetch_remote_novels(base_url=None):
    """Fetches dictionary of {normalized_name: folder_dict} from GDrive Cloudflare Index."""
    base_url = base_url or get_gdrive_url()
    try:
        data = _fetch_gdrive_folder_json(base_url, timeout=20)
        items = data.get('items', [])
        novels = {}
        for item in items:
            if _is_gdrive_folder(item):
                name = item.get('name', '').strip()
                if name:
                    novels[name.lower()] = item
        return novels
    except Exception as e:
        print(f"[!] Note: Remote GDrive index check ({base_url}) skipped: {e}")
        return {}


def _parse_chapter_num_from_name(name: str):
    cleaned = _decode_escaped_unicode(name)
    m = re.search(r'(?:chapter|episode|ch|ep)[-_ ]*(\d+)', cleaned, re.I)
    if m:
        return int(m.group(1))
    m2 = re.match(r'^0*(\d+)\b', os.path.basename(cleaned))
    if m2:
        return int(m2.group(1))
    return None


def discover_remote_novel_contents(folder_url_or_id, download_archives=True, include_audio_tree=True):
    """
    Discovers all chapters, zip archives, metadata assets, fonts, and audio files from a remote
    GDrive novel folder — supporting both:
    - Updated hierarchical structure: Audio/|Audios/, Chapters/, Metadata/
    - Legacy flat structure: cover.*, thumb_bg.*, novelInfo.txt, *.zip, loose chapter files
    """
    result = {
        'structure': 'flat',
        'chapters': {},
        'cover_item': None,
        'thumb_bg_item': None,
        'info_item': None,
        'font_items': [],
        'zip_items': [],
        'audio_items': [],
    }
    try:
        data = _fetch_gdrive_folder_json(folder_url_or_id, timeout=25)
        items = data.get('items', [])
        chapters = {}
        zip_items = []
        subfolders = {}

        def _process_meta_item(item):
            name = item.get('name', '').strip()
            name_lower = name.lower()
            if (name_lower.startswith('cover') or 'cover' in name_lower) and name_lower.endswith(('.jpg', '.jpeg', '.png', '.webp')):
                if result['cover_item'] is None:
                    result['cover_item'] = item
                return True
            if ('thumb_bg' in name_lower or 'thumbnail_bg' in name_lower or 'poster' in name_lower) and name_lower.endswith(('.jpg', '.jpeg', '.png', '.webp')):
                if result['thumb_bg_item'] is None:
                    result['thumb_bg_item'] = item
                return True
            if name_lower == 'novelinfo.txt' or name_lower.endswith('_info.txt'):
                if result['info_item'] is None:
                    result['info_item'] = item
                return True
            if name_lower.endswith(('.otf', '.ttf')):
                result['font_items'].append(item)
                return True
            return False

        def _process_chapter_candidate(item, from_chapters_dir=False):
            name = item.get('name', '').strip()
            name_lower = name.lower()
            mime_lower = (item.get('mimeType') or '').lower()
            if name_lower.endswith('.zip'):
                zip_items.append(item)
                return
            if not from_chapters_dir and _process_meta_item(item):
                return
            is_text_like = (
                name_lower.endswith(('.txt', '.html', '.htm', '.xhtml', '.md'))
                or mime_lower.startswith('text/')
                or (from_chapters_dir and bool(re.search(r'(?:chapter|episode|ch|ep)\s*\d+', name, re.I)))
            )
            if not is_text_like:
                return
            ch_num = _parse_chapter_num_from_name(name)
            if ch_num is not None:
                enriched = dict(item)
                enriched['source'] = 'remote'
                chapters[ch_num] = enriched

        for item in items:
            if _is_gdrive_folder(item):
                subfolders[item.get('name', '').strip().lower()] = item
                continue
            _process_chapter_candidate(item, from_chapters_dir=False)

        meta_folder = subfolders.get('metadata')
        chap_folder = subfolders.get('chapters') or subfolders.get('chapter')
        audio_folder = subfolders.get('audio') or subfolders.get('audios')
        if meta_folder or chap_folder or audio_folder:
            result['structure'] = 'structured'

        # 1. Inspect Metadata/ subfolder (takes precedence over stale root files if both exist)
        if meta_folder and meta_folder.get('id'):
            try:
                m_items = _fetch_gdrive_folder_json(meta_folder.get('url') or meta_folder['id'], timeout=25).get('items', [])
                for m_item in m_items:
                    if not _is_gdrive_folder(m_item):
                        _process_meta_item(m_item)
            except Exception as me:
                print(f"[!] Note scanning Metadata folder: {me}")

        # 2. Inspect Chapters/ subfolder
        if chap_folder and chap_folder.get('id'):
            try:
                c_items = _fetch_gdrive_folder_json(chap_folder.get('url') or chap_folder['id'], timeout=25).get('items', [])
                for c_item in c_items:
                    if not _is_gdrive_folder(c_item):
                        _process_chapter_candidate(c_item, from_chapters_dir=True)
            except Exception as ce:
                print(f"[!] Note scanning Chapters folder: {ce}")

        # 3. Inspect Audio/ or Audios/ tree (direct MP3/Opus files + numbered subfolders)
        if include_audio_tree and audio_folder and audio_folder.get('id'):
            try:
                a_items = _fetch_gdrive_folder_json(audio_folder.get('url') or audio_folder['id'], timeout=25).get('items', [])
                for a_item in a_items:
                    aname = a_item.get('name', '').strip()
                    alow = aname.lower()
                    if _is_gdrive_folder(a_item) and a_item.get('id'):
                        try:
                            sub_items = _fetch_gdrive_folder_json(a_item.get('url') or a_item['id'], timeout=25).get('items', [])
                            mp3s = [s for s in sub_items if s.get('name', '').lower().endswith(('.mp3', '.opus', '.m4a', '.m4b', '.wav'))]
                            epubs = [s for s in sub_items if s.get('name', '').lower().endswith('.epub')]
                            for m_it in mp3s:
                                result['audio_items'].append({
                                    'folder_name': aname,
                                    'audio_item': m_it,
                                    'epub_items': epubs,
                                })
                        except Exception as sub_err:
                            print(f"[!] Note scanning audio subfolder '{aname}': {sub_err}")
                    elif alow.endswith(('.mp3', '.opus', '.m4a', '.m4b', '.wav')):
                        result['audio_items'].append({
                            'folder_name': '',
                            'audio_item': a_item,
                            'epub_items': [],
                        })
            except Exception as ae:
                print(f"[!] Note scanning Audio folder: {ae}")

        # 4. Inspect and map contents of master ZIP archive(s) (both root & Chapters/)
        for z_item in zip_items:
            z_name = z_item.get('name')
            local_zip = os.path.join(NOVEL_DIR, z_name)
            expected_size = z_item.get('size')

            if not os.path.exists(local_zip) or (expected_size and os.path.getsize(local_zip) != expected_size):
                if download_archives:
                    print(f"[i] Downloading master archive '{z_name}' ({z_item.get('size_mb', '')}) from Google Drive...")
                    download_url = z_item.get('download') or f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={z_item.get('id')}"
                    try:
                        os.makedirs(NOVEL_DIR, exist_ok=True)
                        req_z = urllib.request.Request(download_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                        with urllib.request.urlopen(req_z, timeout=90) as resp, open(local_zip, 'wb') as out_z:
                            shutil.copyfileobj(resp, out_z)
                        print(f"[✓] Cached master archive -> {local_zip}")
                    except Exception as ze:
                        print(f"[!] Warning: Could not download remote zip '{z_name}': {ze}")

            if os.path.exists(local_zip):
                try:
                    with zipfile.ZipFile(local_zip, 'r') as zf:
                        for inner_name in zf.namelist():
                            base_in = os.path.basename(inner_name)
                            if not base_in or base_in.startswith('.'):
                                continue
                            if inner_name.lower().endswith(('.txt', '.html', '.htm', '.xhtml')):
                                ch_num = _parse_chapter_num_from_name(base_in)
                                if ch_num is not None and ch_num not in chapters:
                                    chapters[ch_num] = {
                                        'name': _decode_escaped_unicode(base_in),
                                        'source': 'zip',
                                        'zip_path': local_zip,
                                        'inner_name': inner_name,
                                        'size': zf.getinfo(inner_name).file_size,
                                    }
                except Exception as ze:
                    print(f"[!] Warning: Could not read cached zip '{local_zip}': {ze}")

        result['chapters'] = chapters
        result['zip_items'] = zip_items
        return result
    except Exception as e:
        print(f"[!] Error reading remote novel contents: {e}")
        return result


def fetch_remote_novel_contents(folder_url_or_id, download_archives=True):
    """Backward-compatible wrapper returning (chapters, cover_item, thumb_bg_item, info_item)."""
    res = discover_remote_novel_contents(folder_url_or_id, download_archives=download_archives, include_audio_tree=False)
    return res['chapters'], res['cover_item'], res['thumb_bg_item'], res['info_item']

def find_remote_novel(novel_query, remote_novels):
    """Matches query to remote novels dict."""
    if not remote_novels:
        return None, None
    if novel_query and novel_query.strip():
        q = novel_query.strip().lower()
        if q in remote_novels:
            return remote_novels[q]['name'], remote_novels[q]
        for k, item in remote_novels.items():
            if q in k or k in q:
                return item['name'], item
    state = load_state()
    active = state.get("active_novel")
    if active:
        q = active.strip().lower()
        if q in remote_novels:
            return remote_novels[q]['name'], remote_novels[q]
        for k, item in remote_novels.items():
            if q in k or k in q:
                return item['name'], item
    return None, None

def print_remote_status():
    """Prints status of all novels and chapters available on GDrive Worker Index."""
    base_url = get_gdrive_url()
    print(f"\n============================================================")
    print(f"☁️ GOOGLE DRIVE CLOUDFLARE INDEX STATUS")
    print(f"🔗 URL: {base_url}")
    print(f"============================================================")
    novels = fetch_remote_novels(base_url)
    if not novels:
        print("[!] No novels found or GDrive index unreachable.")
        return
        
    state = load_state()
    active = state.get("active_novel", "")
    
    for norm_name, item in sorted(novels.items()):
        name = item.get('name')
        folder_url = item.get('url') or f"https://gdrive-index-worker.cloud-dl.workers.dev/?id={item.get('id')}"
        disc = discover_remote_novel_contents(folder_url, download_archives=False, include_audio_tree=True)
        chapters = disc['chapters']
        cover = disc['cover_item']
        thumb_bg = disc['thumb_bg_item']
        info = disc['info_item']
        fonts = disc.get('font_items', [])
        audios = disc.get('audio_items', [])
        n_state = state.get("novels", {}).get(name, {})
        next_ep = n_state.get("next_start_episode", 1)
        
        is_active_marker = " (ACTIVE NOVEL)" if name.lower() == active.lower() else ""
        print(f"\n📖 Novel: \033[1m{name}\033[0m{is_active_marker} [{disc['structure']}]")
        print(f"   • Folder ID: {item.get('id')}")
        print(f"   • Total Chapters on GDrive: {len(chapters)}")
        if chapters:
            sorted_chs = sorted(chapters.keys())
            print(f"   • Chapter Range: {sorted_chs[0]} to {sorted_chs[-1]}")
            pending = [c for c in sorted_chs if c >= next_ep]
            print(f"   • state.json Pointer: Chapter {next_ep}")
            print(f"   • Pending Unprocessed on GDrive: {len(pending)} chapters (starting at Ch {pending[0] if pending else 'None'})")
        else:
            print(f"   • Chapter Range: (Empty folder)")
        print(f"   • Audio Sources Found: {len(audios)}")
        if fonts:
            print(f"   • Fonts: {[f.get('name') for f in fonts]}")
        if cover:
            print(f"   • Cover Art: {cover.get('name')} ({cover.get('size_mb')})")
        else:
            print(f"   • Cover Art: (None uploaded)")
        if thumb_bg:
            print(f"   • Thumbnail BG: {thumb_bg.get('name')} ({thumb_bg.get('size_mb')})")
        if info:
            print(f"   • Novel Info: {info.get('name')}")
    print(f"\n============================================================\n")

def process_remote_novel_extraction(novel_title, folder_item, target_chapters=None, requested_count=None):
    """
    Downloads requested or scheduled chapters directly from GDrive worker into ./chapters/.
    Packages each chapter with ComicInfo.xml and standard naming for zero-code friction.
    Auto-downloads cover art and updates state.json.
    """
    os.makedirs(CHAPTERS_DIR, exist_ok=True)
    os.makedirs(COMPLETED_DIR, exist_ok=True)
    
    folder_url = folder_item.get('url') or f"https://gdrive-index-worker.cloud-dl.workers.dev/?id={folder_item.get('id')}"
    print(f"\n============================================================")
    print(f"☁️ Remote GDrive Source: {novel_title}")
    print(f"🔗 Folder URL: {folder_url}")
    print(f"============================================================")
    
    discovered = discover_remote_novel_contents(folder_url, download_archives=True, include_audio_tree=False)
    chapters_map = discovered['chapters']
    cover_item = discovered['cover_item']
    thumb_bg_item = discovered['thumb_bg_item']
    info_item = discovered['info_item']
    font_items = discovered.get('font_items', [])
    if not chapters_map:
        print(f"[!] No chapters found in remote folder for {novel_title}.")
        return False
        
    state = load_state()
    state["active_novel"] = novel_title
    n_state = get_novel_state(state, novel_title, default_count=5)
    
    if requested_count is not None and requested_count > 0:
        n_state["chapters_per_video"] = requested_count
        n_state["daily_count"] = requested_count
        
    sorted_chapter_nums = sorted(chapters_map.keys())
    print(f"[i] Remote GDrive has {len(sorted_chapter_nums)} chapters (Range: {sorted_chapter_nums[0]} to {sorted_chapter_nums[-1]}).")
    
    # 1. Download cover art if available
    if cover_item and cover_item.get('download'):
        cov_url = cover_item['download']
        try:
            req = urllib.request.Request(cov_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                cov_bytes = resp.read()
            for cov_dest in [os.path.join(NOVEL_DIR, f"{novel_title}_cover.jpg"), os.path.join(NOVEL_DIR, "cover.jpg"), "cover.jpg"]:
                os.makedirs(os.path.dirname(cov_dest) or ".", exist_ok=True)
                with open(cov_dest, 'wb') as cf:
                    cf.write(cov_bytes)
            print(f"[✓] Downloaded remote cover art -> {cov_dest} ({len(cov_bytes) // 1024} KB)")
        except Exception as e:
            print(f"[!] Note: Could not download remote cover art: {e}")

    # 1b. Download thumbnail background if available
    if thumb_bg_item and thumb_bg_item.get('download'):
        tbg_url = thumb_bg_item['download']
        try:
            req = urllib.request.Request(tbg_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                tbg_bytes = resp.read()
            ext = os.path.splitext(thumb_bg_item.get('name', 'thumb_bg.png'))[1] or '.png'
            for tbg_dest in [os.path.join(NOVEL_DIR, f"{novel_title}_thumb_bg{ext}"), os.path.join(NOVEL_DIR, f"thumb_bg{ext}"), f"thumb_bg{ext}"]:
                os.makedirs(os.path.dirname(tbg_dest) or ".", exist_ok=True)
                with open(tbg_dest, 'wb') as tbf:
                    tbf.write(tbg_bytes)
            print(f"[✓] Downloaded remote thumbnail background -> {tbg_dest} ({len(tbg_bytes) // 1024} KB)")
        except Exception as e:
            print(f"[!] Note: Could not download remote thumbnail background: {e}")

    # 1c. Download novelInfo.txt if available
    if info_item and info_item.get('download'):
        info_url = info_item['download']
        try:
            req = urllib.request.Request(info_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
            with urllib.request.urlopen(req, timeout=15) as resp:
                info_bytes = resp.read()
            # Save strictly to novel/ directory and root, NEVER into CHAPTERS_DIR to prevent it being synthesized as a chapter
            for info_dest in [os.path.join(NOVEL_DIR, f"{novel_title}_info.txt"), os.path.join(NOVEL_DIR, "novelInfo.txt"), "novelInfo.txt"]:
                os.makedirs(os.path.dirname(info_dest) or ".", exist_ok=True)
                with open(info_dest, 'wb') as inf_f:
                    inf_f.write(info_bytes)
            print(f"[✓] Downloaded remote novelInfo.txt -> {info_dest}")
        except Exception as e:
            print(f"[!] Note: Could not download remote novelInfo.txt: {e}")

    # 1d. Download custom .otf/.ttf font(s) if available in Metadata/
    for f_item in font_items:
        f_name = f_item.get('name', '').strip()
        f_url = f_item.get('download')
        if f_name and f_url:
            try:
                req = urllib.request.Request(f_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    f_bytes = resp.read()
                if len(f_bytes) > 512:
                    fonts_dir = os.path.abspath('./fonts')
                    os.makedirs(fonts_dir, exist_ok=True)
                    for font_dest in [os.path.join(fonts_dir, f_name), os.path.join(NOVEL_DIR, f_name)]:
                        os.makedirs(os.path.dirname(font_dest) or '.', exist_ok=True)
                        with open(font_dest, 'wb') as ff:
                            ff.write(f_bytes)
                    print(f"[✓] Downloaded novel font '{f_name}' -> ./fonts/{f_name} ({len(f_bytes) // 1024} KB)")
            except Exception as e:
                print(f"[!] Note: Could not download font '{f_name}': {e}")

    # 2. Determine chapters to extract
    chapters_to_extract = []
    is_manual_selection = False
    
    if target_chapters:
        is_manual_selection = True
        for ch in target_chapters:
            if ch in chapters_map:
                chapters_to_extract.append((ch, chapters_map[ch]))
            else:
                print(f"[!] Warning: Chapter {ch} not found on remote GDrive for {novel_title}.")
    else:
        start_ep = n_state.get("next_start_episode", 1)
        count = n_state.get("chapters_per_video") or n_state.get("daily_count", 5)
        
        start_idx = -1
        for i, num in enumerate(sorted_chapter_nums):
            if num >= start_ep:
                start_idx = i
                break
                
        if start_idx == -1:
            print(f"[i] No chapters >= Chapter {start_ep} found on remote GDrive.")
            return False
            
        target_nums = sorted_chapter_nums[start_idx : start_idx + count]
        for ch in target_nums:
            chapters_to_extract.append((ch, chapters_map[ch]))
            
    if not chapters_to_extract:
        print("[!] No chapters available to extract from remote GDrive.")
        return False
        
    print(f"[i] Streaming/extracting {len(chapters_to_extract)} chapter(s): {[c[0] for c in chapters_to_extract]}...")
    
    last_extracted_num = n_state.get("next_start_episode", 1)
    for ep_num, item in chapters_to_extract:
        filename = os.path.basename(item.get('name', f"Chapter {ep_num}.txt"))
        last_extracted_num = max(last_extracted_num, ep_num)
        
        content_bytes = None
        source_type = item.get('source', 'remote')

        if source_type == 'zip':
            try:
                with zipfile.ZipFile(item['zip_path'], 'r') as zf:
                    content_bytes = zf.read(item['inner_name'])
            except Exception as e:
                print(f"[✗] Failed to extract {filename} from {item.get('zip_path')}: {e}")
                continue
        else:
            download_url = item.get('download') or f"https://gdrive-index-worker.cloud-dl.workers.dev/download?id={item.get('id')}"
            try:
                req = urllib.request.Request(download_url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                with urllib.request.urlopen(req, timeout=25) as resp:
                    content_bytes = resp.read()
            except Exception as e:
                print(f"[✗] Failed to stream {filename} from {download_url}: {e}")
                continue
            
        clean_ch_name = _decode_escaped_unicode(os.path.basename(filename))
        clean_ch_name = re.sub(r'\.(?:txt|html?|xhtml|md|zip|epub)$', '', clean_ch_name, flags=re.I)
        clean_ch_name = re.sub(r'^\d+\s*[-_ ]+\s*', '', clean_ch_name)
        clean_ch_name = re.sub(r'^(Volume\s*\d+[_ -]*|Episode\s*\d+[_ -]*|Chapter\s*\d+[_ -]*)+', '', clean_ch_name, flags=re.I)
        clean_ch_name = re.sub(r'^\d+\s*', '', clean_ch_name)
        clean_ch_name = re.sub(r'[\/\\:\*\?"<>\|]', '_', clean_ch_name)
        clean_ch_name = re.sub(r'^[-_ :]+', '', clean_ch_name).strip(' _-')
        dest_zip_name = f"Chapter {ep_num:02d}_{clean_ch_name}.zip" if clean_ch_name else f"Chapter {ep_num:02d}.zip"
        dest_path = os.path.join(CHAPTERS_DIR, dest_zip_name)
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        if filename.lower().endswith('.zip'):
            with open(dest_path, 'wb') as out_f:
                out_f.write(content_bytes)
        else:
            with zipfile.ZipFile(dest_path, 'w', zipfile.ZIP_DEFLATED) as chapter_zip:
                ext = os.path.splitext(filename)[1].lower()
                if ext in ['.html', '.htm', '.xhtml']:
                    chapter_zip.writestr("001.html", content_bytes)
                else:
                    chapter_zip.writestr("001.txt", content_bytes)
                    
                ch_title = f"Chapter {ep_num}: {clean_ch_name}" if clean_ch_name else f"Chapter {ep_num}"
                comic_info = f"""<?xml version="1.0" encoding="utf-8"?>
<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <Title>{ch_title}</Title>
  <Series>{novel_title}</Series>
  <Number>{ep_num}</Number>
</ComicInfo>"""
                chapter_zip.writestr("ComicInfo.xml", comic_info)
                
        source_label = "cached ZIP" if source_type == 'zip' else "GDrive"
        print(f"[✓] Prepared Chapter {ep_num} ({source_label}) -> {dest_path}")
        
    # Update state for this novel
    if not is_manual_selection:
        n_state["next_start_episode"] = last_extracted_num + 1
        save_state(state)
    else:
        if last_extracted_num >= n_state.get("next_start_episode", 1):
            n_state["next_start_episode"] = last_extracted_num + 1
        save_state(state)
        
    print(f"\n✨ SUCCESS: {len(chapters_to_extract)} chapters streamed from GDrive into '{CHAPTERS_DIR}' for '{novel_title}' ✨")
    return True

def parse_chapter_spec(spec_str: str) -> list:
    """
    Parses flexible chapter specification strings like:
    - "3, 8, 13" -> [3, 8, 13]
    - "1-5, 10, 20-22" -> [1, 2, 3, 4, 5, 10, 20, 21, 22]
    - "15" -> [15]
    """
    if not spec_str or not spec_str.strip():
        return []
        
    chapters = []
    parts = re.split(r'[,;\s]+', spec_str.strip())
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if '-' in p:
            range_parts = p.split('-')
            if len(range_parts) == 2 and range_parts[0].isdigit() and range_parts[1].isdigit():
                start = int(range_parts[0])
                end = int(range_parts[1])
                chapters.extend(range(min(start, end), max(start, end) + 1))
        elif p.isdigit():
            chapters.append(int(p))
            
    seen = set()
    return [c for c in sorted(chapters) if not (c in seen or seen.add(c))]

def extract_chapter_number(name):
    """Extracts integer chapter number from filename or title."""
    m = re.search(r'(?:chapter|episode|ch|ep)[-_ ]*(\d+)', name, re.I)
    if m:
        return int(m.group(1))
    m2 = re.search(r'(\d+)', name)
    if m2:
        return int(m2.group(1))
    return 999999

def load_state():
    """Loads state.json supporting both per-novel and legacy formats."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if "next_start_episode" in data and "novels" not in data:
                    # Seamlessly migrate legacy state
                    return {
                        "active_novel": "Shadow Slave",
                        "novels": {
                            "Shadow Slave": {
                                "next_start_episode": data.get("next_start_episode", 1),
                                "daily_count": data.get("daily_count", 5)
                            }
                        }
                    }
                return data
        except Exception as e:
            print(f"[!] Warning reading {STATE_FILE}: {e}")
    return {"active_novel": "Shadow Slave", "novels": {}}

def get_novel_state(state, novel_name, default_count=5):
    """Retrieves or initializes progress state for a specific novel."""
    if "novels" not in state:
        state["novels"] = {}
    if novel_name not in state["novels"]:
        state["novels"][novel_name] = {
            "next_start_episode": 1,
            "chapters_per_video": default_count,
            "daily_count": default_count
        }
    else:
        if "chapters_per_video" not in state["novels"][novel_name]:
            state["novels"][novel_name]["chapters_per_video"] = state["novels"][novel_name].get("daily_count", default_count)
    return state["novels"][novel_name]

def save_state(state):
    """Saves state.json."""
    try:
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2)
        print(f"[✓] Saved updated state to {STATE_FILE}")
    except Exception as e:
        print(f"[!] Warning: Failed to save {STATE_FILE}: {e}")

def list_available_novels():
    """Returns list of (novel_title, zip_path) for all novel archives in ./novel/."""
    if not os.path.exists(NOVEL_DIR):
        return []
    novels = []
    for f in sorted(os.listdir(NOVEL_DIR)):
        if f.lower().endswith('.zip') and not f.startswith('.'):
            title = os.path.splitext(f)[0].strip()
            novels.append((title, os.path.join(NOVEL_DIR, f)))
    return novels

def find_novel_zip(novel_query=None):
    """
    Finds novel ZIP matching query or falls back to active novel.
    Returns: (novel_title, zip_path) or (None, None)
    """
    available = list_available_novels()
    if not available:
        return None, None
        
    if novel_query and novel_query.strip():
        q = novel_query.strip().lower()
        for title, path in available:
            if title.lower() == q:
                return title, path
        for title, path in available:
            if q in title.lower():
                return title, path
                
    # Fallback to active novel in state or first available
    state = load_state()
    active = state.get("active_novel")
    if active:
        for title, path in available:
            if title.lower() == active.lower():
                return title, path
                
    return available[0]

def process_missed_chapters():
    """
    Extracts any pending ZIP archive or chapter files from ./missed_ch/.
    Moves processed archives to ./missed_ch/completed/.
    """
    if not os.path.exists(MISSED_DIR):
        return False
        
    os.makedirs(CHAPTERS_DIR, exist_ok=True)
    os.makedirs(MISSED_COMPLETED_DIR, exist_ok=True)
    
    missed_zips = [
        os.path.join(MISSED_DIR, f) for f in os.listdir(MISSED_DIR)
        if f.lower().endswith('.zip') and not f.startswith('.') and f != "completed"
    ]
    
    if not missed_zips:
        return False
        
    print(f"\n============================================================")
    print(f"🎯 MISSED CHAPTERS MODE: Found {len(missed_zips)} ZIP(s) in '{MISSED_DIR}'")
    print(f"============================================================")
    
    extracted_total = 0
    for m_zip in missed_zips:
        print(f"[i] Extracting missed chapter archive: {os.path.basename(m_zip)}")
        try:
            with zipfile.ZipFile(m_zip, 'r') as z:
                all_entries = z.namelist()
                
                # Check for cover image inside the zip
                cover_entries = [e for e in all_entries if e.lower().endswith(('.jpg', '.jpeg', '.png')) and not e.startswith('__MACOSX')]
                if cover_entries:
                    cover_data = z.read(cover_entries[0])
                    for dest_cov in [os.path.join(NOVEL_DIR, 'cover.jpg'), 'cover.jpg']:
                        try:
                            os.makedirs(os.path.dirname(dest_cov), exist_ok=True)
                            with open(dest_cov, 'wb') as cov_f:
                                cov_f.write(cover_data)
                            print(f"[✓] Extracted custom cover art from zip -> {dest_cov}")
                        except Exception:
                            pass
                
                chapter_entries = [
                    e for e in all_entries 
                    if not e.startswith('__MACOSX') and not os.path.basename(e).startswith('.')
                    and e.lower().endswith(('.html', '.htm', '.txt', '.zip', '.xhtml'))
                ]
                
                chapter_entries.sort(key=lambda x: extract_chapter_number(os.path.basename(x)))
                
                for entry in chapter_entries:
                    filename = os.path.basename(entry)
                    ep_num = extract_chapter_number(filename)
                    content_bytes = z.read(entry)
                    
                    clean_ch_name = os.path.splitext(filename)[0]
                    clean_ch_name = re.sub(r'^\d+\s*[-_ ]+\s*', '', clean_ch_name)
                    clean_ch_name = re.sub(r'^(Volume\s*\d+[_ -]*|Episode\s*\d+[_ -]*|Chapter\s*\d+[_ -]*)+', '', clean_ch_name, flags=re.I)
                    clean_ch_name = re.sub(r'^\d+\s*', '', clean_ch_name)
                    clean_ch_name = re.sub(r'^\d+\s*', '', clean_ch_name)
                    clean_ch_name = re.sub(r'^[-_ :]+', '', clean_ch_name).strip(' _-')
                    dest_zip_name = f"Chapter {ep_num:02d}_{clean_ch_name}.zip" if clean_ch_name else f"Chapter {ep_num:02d}.zip"
                    dest_path = os.path.join(CHAPTERS_DIR, dest_zip_name)
                    
                    if filename.lower().endswith('.zip'):
                        with open(dest_path, 'wb') as out_f:
                            out_f.write(content_bytes)
                    else:
                        with zipfile.ZipFile(dest_path, 'w', zipfile.ZIP_DEFLATED) as chapter_zip:
                            ext = os.path.splitext(filename)[1].lower()
                            if ext in ['.html', '.htm', '.xhtml']:
                                chapter_zip.writestr("001.html", content_bytes)
                            else:
                                chapter_zip.writestr("001.txt", content_bytes)
                            comic_info = f"""<?xml version="1.0" encoding="utf-8"?>
<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <Title>Chapter {ep_num}</Title>
  <Series>Audiobook</Series>
  <Number>{ep_num}</Number>
</ComicInfo>"""
                            chapter_zip.writestr("ComicInfo.xml", comic_info)
                    
                    print(f"[✓] Extracted missed chapter: Chapter {ep_num} -> {dest_path}")
                    extracted_total += 1
                    
            dest_archive = os.path.join(MISSED_COMPLETED_DIR, os.path.basename(m_zip))
            shutil.move(m_zip, dest_archive)
            print(f"[✓] Moved processed archive to: {dest_archive}")
        except Exception as e:
            print(f"[!] Error processing missed chapter archive {m_zip}: {e}")
            
    if extracted_total > 0:
        print(f"\n✨ SUCCESS: {extracted_total} missed chapters extracted to '{CHAPTERS_DIR}' ✨")
        return True
    return False

def process_novel_extraction(novel_title, master_zip_path, target_chapters=None, requested_count=None):
    """
    Extracts target or scheduled chapters from the novel ZIP into ./chapters/.
    Auto-extracts any embedded cover image.
    Updates per-novel state counter and chapters_per_video in state.json.
    """
    os.makedirs(CHAPTERS_DIR, exist_ok=True)
    os.makedirs(COMPLETED_DIR, exist_ok=True)
    
    state = load_state()
    state["active_novel"] = novel_title
    n_state = get_novel_state(state, novel_title, default_count=5)
    
    if requested_count is not None and requested_count > 0:
        n_state["chapters_per_video"] = requested_count
        n_state["daily_count"] = requested_count
    
    print(f"\n============================================================")
    print(f"📖 Processing Novel: {novel_title}")
    print(f"📦 Master ZIP: {os.path.basename(master_zip_path)}")
    print(f"============================================================")
    
    with zipfile.ZipFile(master_zip_path, 'r') as z:
        all_entries = z.namelist()
        
        # 1. Check for embedded cover art inside the novel zip
        cover_entries = [e for e in all_entries if e.lower().endswith(('.jpg', '.jpeg', '.png')) and not e.startswith('__MACOSX')]
        if cover_entries:
            cover_data = z.read(cover_entries[0])
            for cov_dest in [os.path.join(NOVEL_DIR, f"{novel_title}_cover.jpg"), os.path.join(NOVEL_DIR, "cover.jpg"), "cover.jpg"]:
                try:
                    os.makedirs(os.path.dirname(cov_dest), exist_ok=True)
                    with open(cov_dest, 'wb') as cf:
                        cf.write(cover_data)
                    print(f"[✓] Auto-extracted cover art from inside ZIP -> {cov_dest}")
                except Exception:
                    pass
                    
        # 2. Filter chapter files
        chapter_entries = [
            e for e in all_entries 
            if not e.startswith('__MACOSX') and not os.path.basename(e).startswith('.')
            and e.lower().endswith(('.html', '.htm', '.txt', '.zip', '.xhtml'))
        ]
        
        if not chapter_entries:
            print(f"[✗] Error: No HTML/TXT/ZIP chapter files found inside {master_zip_path}")
            return False
            
        # Map chapter numbers to entries
        ch_map = {}
        for entry in chapter_entries:
            num = extract_chapter_number(os.path.basename(entry))
            ch_map[num] = entry
            
        sorted_chapter_nums = sorted(ch_map.keys())
        print(f"[i] Found {len(sorted_chapter_nums)} total chapters (Range: {sorted_chapter_nums[0]} to {sorted_chapter_nums[-1]}).")
        
        # 3. Determine which chapters to extract
        chapters_to_extract = []
        is_manual_selection = False
        
        if target_chapters:
            # Custom chapters requested (e.g. [3, 8, 13] or [1, 2, 3, 4, 5])
            is_manual_selection = True
            for ch in target_chapters:
                if ch in ch_map:
                    chapters_to_extract.append((ch, ch_map[ch]))
                else:
                    print(f"[!] Warning: Chapter {ch} not found in {novel_title} archive.")
        else:
            start_ep = n_state.get("next_start_episode", 1)
            count = n_state.get("chapters_per_video") or n_state.get("daily_count", 5)
            
            start_idx = 0
            for i, num in enumerate(sorted_chapter_nums):
                if num >= start_ep:
                    start_idx = i
                    break
                    
            target_nums = sorted_chapter_nums[start_idx : start_idx + count]
            for ch in target_nums:
                chapters_to_extract.append((ch, ch_map[ch]))
                
        if not chapters_to_extract:
            print("[!] No chapters available to extract.")
            return False
            
        print(f"[i] Extracting {len(chapters_to_extract)} chapters: {[c[0] for c in chapters_to_extract]}...")
        
        last_extracted_num = n_state.get("next_start_episode", 1)
        for ep_num, entry in chapters_to_extract:
            filename = os.path.basename(entry)
            content_bytes = z.read(entry)
            last_extracted_num = max(last_extracted_num, ep_num)
            
            clean_ch_name = _decode_escaped_unicode(os.path.basename(filename))
            clean_ch_name = re.sub(r'\.(?:txt|html?|xhtml|md|zip|epub)$', '', clean_ch_name, flags=re.I)
            clean_ch_name = re.sub(r'^\d+\s*[-_ ]+\s*', '', clean_ch_name)
            clean_ch_name = re.sub(r'^(Volume\s*\d+[_ -]*|Episode\s*\d+[_ -]*|Chapter\s*\d+[_ -]*)+', '', clean_ch_name, flags=re.I)
            clean_ch_name = re.sub(r'^\d+\s*', '', clean_ch_name)
            clean_ch_name = re.sub(r'[\/\\:\*\?"<>\|]', '_', clean_ch_name)
            clean_ch_name = re.sub(r'^[-_ :]+', '', clean_ch_name).strip(' _-')
            dest_zip_name = f"Chapter {ep_num:02d}_{clean_ch_name}.zip" if clean_ch_name else f"Chapter {ep_num:02d}.zip"
            dest_path = os.path.join(CHAPTERS_DIR, dest_zip_name)
            os.makedirs(os.path.dirname(dest_path), exist_ok=True)
            
            if filename.lower().endswith('.zip'):
                with open(dest_path, 'wb') as out_f:
                    out_f.write(content_bytes)
            else:
                with zipfile.ZipFile(dest_path, 'w', zipfile.ZIP_DEFLATED) as chapter_zip:
                    ext = os.path.splitext(filename)[1].lower()
                    if ext in ['.html', '.htm', '.xhtml']:
                        chapter_zip.writestr("001.html", content_bytes)
                    else:
                        chapter_zip.writestr("001.txt", content_bytes)
                        
                    comic_info = f"""<?xml version="1.0" encoding="utf-8"?>
<ComicInfo xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
  <Title>Chapter {ep_num}</Title>
  <Series>{novel_title}</Series>
  <Number>{ep_num}</Number>
</ComicInfo>"""
                    chapter_zip.writestr("ComicInfo.xml", comic_info)
                    
            print(f"[✓] Extracted Chapter {ep_num} -> {dest_path}")
            
        # Update state for this novel
        if not is_manual_selection:
            n_state["next_start_episode"] = last_extracted_num + 1
            save_state(state)
        else:
            # If manual selection was advancing past current, sync counter
            if last_extracted_num >= n_state.get("next_start_episode", 1):
                n_state["next_start_episode"] = last_extracted_num + 1
            save_state(state)
            
        print(f"\n✨ SUCCESS: {len(chapters_to_extract)} chapters prepared in '{CHAPTERS_DIR}' for '{novel_title}' ✨")
        return True

def main():
    parser = argparse.ArgumentParser(description="Extract novel chapters for Audiobook synthesis (Supports GDrive Cloudflare Index & Local Archives).")
    parser.add_argument("-n", "--novel", help="Novel name or substring match (default: active novel in state.json or novel/ folder).")
    parser.add_argument("-c", "--chapters", help="Flexible chapter selection (e.g. '3, 8, 13' or '1-5, 10, 20-22' or blank for auto).")
    parser.add_argument("-s", "--start", type=int, help="Starting chapter number (alternative to --chapters).")
    parser.add_argument("-k", "--count", type=int, help="Number of chapters (default: from state.json or 5).")
    parser.add_argument("-m", "--only-missing", action="store_true", help="Process only missed_ch/ directory.")
    parser.add_argument("--remote-status", action="store_true", help="Inspect and list all novels and chapters on remote GDrive Index.")
    parser.add_argument("--prefer-local", action="store_true", help="Force local novel ZIP archives instead of checking remote GDrive.")
    
    # Also support positional arguments for backward compatibility
    parser.add_argument("pos_args", nargs="*", help="Positional arguments (e.g. start_ep count).")
    
    args = parser.parse_args()

    # 1. Inspect remote status mode
    if args.remote_status:
        print_remote_status()
        return 0
    
    # 2. Missed chapters mode
    if args.only_missing:
        if process_missed_chapters():
            return 0
        else:
            print("[i] 'only-missing' mode requested, but no pending ZIPs were found in ./missed_ch/. Exiting cleanly.")
            return 0
            
    # 3. Determine target chapters
    target_chapters = []
    if args.chapters:
        target_chapters = parse_chapter_spec(args.chapters)
    elif args.start is not None:
        count = args.count if args.count is not None else 5
        target_chapters = list(range(args.start, args.start + count))
    elif args.pos_args:
        # Positional arguments: [start_ep, count] or [spec]
        numeric_pos = [int(p) for p in args.pos_args if p.isdigit()]
        if len(numeric_pos) >= 2:
            target_chapters = list(range(numeric_pos[0], numeric_pos[0] + numeric_pos[1]))
        elif len(numeric_pos) == 1:
            target_chapters = [numeric_pos[0]]
        else:
            target_chapters = parse_chapter_spec(" ".join(args.pos_args))

    # 4. Try Remote GDrive Cloudflare Index First (unless user explicitly requested local)
    if not args.prefer_local:
        remote_novels = fetch_remote_novels()
        r_name, r_folder = find_remote_novel(args.novel, remote_novels)
        if r_folder:
            folder_url = r_folder.get('url') or f"https://gdrive-index-worker.cloud-dl.workers.dev/?id={r_folder.get('id')}"
            rem_chapters, _, _, _ = fetch_remote_novel_contents(folder_url)
            
            # Check if remote novel satisfies the requested chapters or auto-scheduled start
            use_remote = False
            if target_chapters:
                # If at least one of target chapters exists remotely, stream from remote
                matched_remote = [ch for ch in target_chapters if ch in rem_chapters]
                if matched_remote:
                    use_remote = True
            else:
                # Auto-schedule: check if state.json next_start_episode is in remote chapters
                state = load_state()
                n_state = get_novel_state(state, r_name, default_count=5)
                start_ep = n_state.get("next_start_episode", 1)
                if any(ch >= start_ep for ch in rem_chapters.keys()):
                    use_remote = True

            if use_remote:
                print(f"[i] Matched remote novel on GDrive: \033[1m{r_name}\033[0m")
                success = process_remote_novel_extraction(r_name, r_folder, target_chapters, args.count)
                if success:
                    return 0
                else:
                    print(f"[!] Remote extraction was incomplete. Falling back to local archives...")

    # 5. Local Archive Extraction Fallback (if remote index does not have requested chapters)
    novel_title, master_zip = find_novel_zip(args.novel)
    if not master_zip:
        print(f"[✗] Error: Requested chapter(s) not found on Google Drive Cloudflare Index, and no local ZIP archive exists in '{NOVEL_DIR}'.")
        print(f"[i] Please upload the missing chapter(s) to your Google Drive folder: {get_gdrive_url()}")
        return 1
        
    return 0 if process_novel_extraction(novel_title, master_zip, target_chapters, args.count) else 1

if __name__ == '__main__':
    sys.exit(main())
