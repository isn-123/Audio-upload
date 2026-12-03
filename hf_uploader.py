#!/usr/bin/env python3
"""
hf_uploader.py - Hugging Face Dataset Storage Uploader (Audio-First Edition)

Uploads audiobooks, cover art, synchronized subtitles (.srt, .lrc, _subtitles.json),
and chapter timelines (_timeline.json) disguised as neutral .dat files to Hugging Face
datasets, updates remote db.json + manifest.json in a single batched pass, and publishes
a responsive web frontend (index.html).
"""

import hashlib
import json
import os
import random
import re
import time
import urllib.parse
import zipfile
from datetime import datetime, timezone

try:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
except ImportError:
    CommitOperationAdd = None
    CommitOperationDelete = None
    HfApi = None
    hf_hub_download = None


def _hf_call_with_backoff(fn, *args, max_retries: int = 6, base_delay: float = 4.0, label: str = "HF API", **kwargs):
    """Executes an HF Hub API call with exponential backoff & jitter on HTTP 429 / 5xx rate limits."""
    last_err = None
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as err:
            last_err = err
            msg = str(err)
            resp = getattr(err, "response", None)
            status = getattr(resp, "status_code", None)
            is_retryable = (
                status in (429, 500, 502, 503, 504)
                or "429" in msg
                or "Too Many Requests" in msg
                or "rate limit" in msg.lower()
                or "timed out" in msg.lower()
            )
            if not is_retryable or attempt >= max_retries - 1:
                raise
            retry_after = None
            try:
                if resp and getattr(resp, "headers", None):
                    ra = resp.headers.get("Retry-After")
                    if ra:
                        retry_after = float(ra)
            except Exception:
                retry_after = None
            wait_sec = retry_after if (retry_after and retry_after > 0) else min(90.0, base_delay * (2 ** attempt))
            wait_sec += random.uniform(0.6, 2.8)
            print(f"[!] [{label}] Transient/429 error ({status or 'rate-limit'}); waiting {wait_sec:.1f}s (retry {attempt + 1}/{max_retries - 1})...", flush=True)
            time.sleep(wait_sec)
    raise last_err


def _hf_commit_operations(api, repo_id: str, repo_type: str, ops: list, commit_message: str):
    """Commits multiple file add/delete operations atomically into ONE HF commit with rate-limit backoff."""
    if not ops:
        return None
    if hasattr(api, "create_commit") and CommitOperationAdd is not None:
        return _hf_call_with_backoff(
            api.create_commit,
            repo_id=repo_id,
            repo_type=repo_type,
            operations=ops,
            commit_message=commit_message,
            label="HF create_commit",
        )
    for op in ops:
        if hasattr(op, "path_or_fileobj"):
            _hf_call_with_backoff(
                api.upload_file,
                path_or_fileobj=op.path_or_fileobj,
                path_in_repo=op.path_in_repo,
                repo_id=repo_id,
                repo_type=repo_type,
                label=f"HF upload {os.path.basename(op.path_in_repo)}",
            )
    return None


HTML_FRONTEND_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Audiobook Archive - Direct Downloader</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: #151c2e;
            --border-color: #232d45;
            --text-main: #f1f5f9;
            --text-dim: #94a3b8;
            --accent: #38bdf8;
            --accent-glow: rgba(56, 189, 248, 0.15);
            --btn-bg: #1e293b;
            --btn-hover: #0284c7;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            background-color: var(--bg-color);
            color: var(--text-main);
            font-family: 'Inter', sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            padding: 2rem 1rem;
        }
        .container { max-width: 1000px; margin: 0 auto; width: 100%; }
        header { text-align: center; margin-bottom: 2rem; }
        h1 { font-size: 2rem; font-weight: 700; color: var(--accent); margin-bottom: 0.5rem; letter-spacing: -0.5px; }
        p.subtitle { color: var(--text-dim); font-size: 0.95rem; }
        .stats-bar { display: flex; gap: 1.5rem; justify-content: center; margin: 1.5rem 0; flex-wrap: wrap; }
        .stat-badge {
            background: var(--card-bg); border: 1px solid var(--border-color);
            padding: 0.5rem 1rem; border-radius: 9999px; font-size: 0.85rem; color: var(--text-dim);
        }
        .stat-badge strong { color: var(--text-main); font-weight: 600; }
        .search-box { position: relative; margin-bottom: 1.5rem; }
        .search-input {
            width: 100%; background: var(--card-bg); border: 1px solid var(--border-color);
            border-radius: 12px; padding: 0.85rem 1.25rem 0.85rem 2.75rem; font-size: 0.95rem;
            color: var(--text-main); outline: none; transition: border-color 0.2s;
        }
        .search-input:focus { border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-glow); }
        .search-icon { position: absolute; left: 1rem; top: 50%; transform: translateY(-50%); color: var(--text-dim); }
        .file-list { display: flex; flex-direction: column; gap: 0.75rem; }
        .file-card {
            background: var(--card-bg); border: 1px solid var(--border-color); border-radius: 12px;
            padding: 1.1rem 1.25rem; display: flex; justify-content: space-between; align-items: center;
            transition: all 0.2s; gap: 1rem;
        }
        .file-card:hover { border-color: #3b82f6; transform: translateY(-1px); }
        .file-info { flex: 1; min-width: 0; }
        .file-name { font-weight: 600; font-size: 0.95rem; margin-bottom: 0.35rem; word-break: break-all; color: #fff; }
        .file-meta { font-size: 0.8rem; color: var(--text-dim); font-family: 'JetBrains Mono', monospace; display: flex; gap: 1rem; }
        .file-actions { display: flex; gap: 0.5rem; align-items: center; }
        .btn {
            background: var(--btn-bg); border: 1px solid var(--border-color); color: var(--text-main);
            padding: 0.6rem 1rem; border-radius: 8px; font-size: 0.85rem; font-weight: 500;
            cursor: pointer; text-decoration: none; display: inline-flex; align-items: center; gap: 0.4rem; transition: all 0.2s;
        }
        .btn:hover { background: var(--btn-hover); color: #fff; border-color: transparent; }
        .btn-primary { background: #0284c7; color: #fff; border: none; }
        .btn-primary:hover { background: #0369a1; }
        .toast {
            position: fixed; bottom: 2rem; right: 2rem; background: #10b981; color: #fff;
            padding: 0.75rem 1.25rem; border-radius: 8px; font-size: 0.9rem; font-weight: 500;
            display: none; box-shadow: 0 4px 12px rgba(0,0,0,0.3); z-index: 100;
        }
        .empty-state { text-align: center; padding: 3rem 1rem; color: var(--text-dim); }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>Audiobook Archive</h1>
            <p class="subtitle">Direct High-Speed Downloads with original filenames restored automatically.</p>
            <div class="stats-bar">
                <div class="stat-badge">Total Files: <strong id="total-count">0</strong></div>
                <div class="stat-badge">Total Storage: <strong id="total-size">0 MB</strong></div>
            </div>
        </header>
        <div class="search-box">
            <span class="search-icon">🔍</span>
            <input type="text" id="search" class="search-input" placeholder="Search files by title, chapter, or date..." oninput="filterFiles()">
        </div>
        <div class="file-list" id="file-list">
            <div class="empty-state">Loading archive database...</div>
        </div>
    </div>
    <div class="toast" id="toast"></div>
    <script>
        let allFiles = [];
        async function loadDatabase() {
            try {
                const res = await fetch('db.json?t=' + Date.now());
                if (!res.ok) throw new Error('Failed to load db.json');
                allFiles = await res.json();
                renderFiles(allFiles);
                updateStats(allFiles);
            } catch (err) {
                document.getElementById('file-list').innerHTML =
                    '<div class="empty-state" style="color: #ef4444;">Failed to load files database.</div>';
            }
        }
        function updateStats(files) {
            document.getElementById('total-count').textContent = files.length;
            const totalMb = files.reduce((acc, f) => acc + (f.size_mb || 0), 0);
            document.getElementById('total-size').textContent = (totalMb / 1024).toFixed(2) + ' GB';
        }
        function renderFiles(files) {
            const listEl = document.getElementById('file-list');
            if (files.length === 0) {
                listEl.innerHTML = '<div class="empty-state">No matching files found.</div>';
                return;
            }
            listEl.innerHTML = files.map(file => {
                const dateStr = file.uploaded_at ? new Date(file.uploaded_at).toLocaleDateString() : '';
                return `
                    <div class="file-card">
                        <div class="file-info">
                            <div class="file-name">${escapeHtml(file.original_name)}</div>
                            <div class="file-meta">
                                <span>📦 ${file.size_mb} MB</span>
                                <span>📅 ${dateStr}</span>
                            </div>
                        </div>
                        <div class="file-actions">
                            <button class="btn btn-primary" onclick="downloadFile('${file.download_url}', '${escapeHtml(file.original_name)}')">⬇️ Download</button>
                            <button class="btn" onclick="copyAria2('${file.download_url}', '${escapeHtml(file.original_name)}')">⚡ aria2</button>
                        </div>
                    </div>`;
            }).join('');
        }
        function filterFiles() {
            const q = document.getElementById('search').value.toLowerCase();
            renderFiles(allFiles.filter(f => f.original_name.toLowerCase().includes(q)));
        }
        function downloadFile(url, originalName) {
            const a = document.createElement("a");
            a.href = url + (url.includes('?') ? '&' : '?') + 'download=true';
            a.download = originalName;
            a.target = "_blank";
            document.body.appendChild(a);
            a.click();
            a.remove();
            showToast(`🚀 Started download for "${originalName}"`);
        }
        function copyAria2(url, originalName) {
            const cmd = `aria2c -s 16 -x 16 -o "${originalName}" "${url}"`;
            navigator.clipboard.writeText(cmd);
            showToast("📋 aria2c command copied to clipboard!");
        }
        function showToast(msg) {
            const toast = document.getElementById('toast');
            toast.textContent = msg;
            toast.style.display = 'block';
            setTimeout(() => { toast.style.display = 'none'; }, 3000);
        }
        function escapeHtml(str) {
            return String(str).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');
        }
        loadDatabase();
    </script>
</body>
</html>
"""


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def generate_disguised_name(filepath: str) -> tuple[str, str]:
    """Generates a deterministic 16-char hash identifier and neutral .dat filename."""
    hasher = hashlib.sha256()
    size = os.path.getsize(filepath)
    with open(filepath, "rb") as f:
        hasher.update(f.read(1024 * 1024))
    hasher.update(str(size).encode())
    file_id = hasher.hexdigest()[:16]
    return file_id, f"{file_id}.dat"


def _parse_chapter_bounds(chapter_range: str) -> tuple:
    if not chapter_range:
        return None, None
    nums = re.findall(r"\d+", chapter_range)
    if len(nums) >= 2:
        return int(nums[0]), int(nums[1])
    if len(nums) == 1:
        return int(nums[0]), int(nums[0])
    return None, None


def _update_remote_indexes(api, repo_id: str, repo_type: str, token: str, folder: str, new_records: list):
    """Updates remote db.json, manifest.json, and index.html atomically in ONE commit."""
    db_filename = f"{folder}/db.json" if folder else "db.json"
    html_filename = f"{folder}/index.html" if folder else "index.html"

    db_records = []
    try:
        downloaded_path = _hf_call_with_backoff(
            hf_hub_download, repo_id=repo_id, filename=db_filename, repo_type=repo_type, token=token, label="HF dl db.json"
        )
        with open(downloaded_path, "r", encoding="utf-8") as f:
            db_records = json.load(f)
        if not isinstance(db_records, list):
            db_records = []
    except Exception:
        db_records = []

    for nrec in new_records:
        existing_idx = next(
            (
                i
                for i, r in enumerate(db_records)
                if r.get("id") == nrec["id"]
                or (nrec.get("role") in ("series_cover", "series_poster") and r.get("role") == nrec.get("role"))
                or (nrec.get("original_name") and r.get("original_name") == nrec.get("original_name") and r.get("role") == nrec.get("role"))
            ),
            None,
        )
        if existing_idx is not None:
            db_records[existing_idx] = nrec
        else:
            db_records.insert(0, nrec)

    ts = int(time.time())
    pid = os.getpid()
    tmp_db_path = f"tmp_hf_db_{pid}_{ts}.json"
    tmp_m_path = f"tmp_manifest_{pid}_{ts}.json"
    tmp_html_path = f"tmp_index_{pid}_{ts}.html"
    try:
        with open(tmp_db_path, "w", encoding="utf-8") as f:
            json.dump(db_records, f, indent=2, ensure_ascii=False)

        with open(tmp_html_path, "w", encoding="utf-8") as f:
            f.write(HTML_FRONTEND_TEMPLATE)

        manifest_ready = False
        if folder:
            try:
                manifest_records = []
                try:
                    m_path = _hf_call_with_backoff(
                        hf_hub_download, repo_id=repo_id, filename="manifest.json", repo_type=repo_type, token=token, label="HF dl manifest.json"
                    )
                    with open(m_path, "r", encoding="utf-8") as mf:
                        manifest_records = json.load(mf).get("novels", [])
                except Exception:
                    manifest_records = []
                if folder not in manifest_records:
                    manifest_records.append(folder)
                with open(tmp_m_path, "w", encoding="utf-8") as mf:
                    json.dump({"novels": manifest_records, "updated_at": _utc_iso()}, mf, indent=2)
                manifest_ready = True
            except Exception as me:
                print(f"[!] [HF] Warning preparing manifest.json: {me}", flush=True)

        if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
            ops = [
                CommitOperationAdd(path_in_repo=db_filename, path_or_fileobj=tmp_db_path),
                CommitOperationAdd(path_in_repo=html_filename, path_or_fileobj=tmp_html_path),
            ]
            if manifest_ready:
                ops.append(CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=tmp_m_path))
            _hf_commit_operations(api, repo_id, repo_type, ops, f"Update HF index for {folder or 'root'} ({len(new_records)} record(s))")
            print(f"[✓] [HF] Updated '{db_filename}' + indexes atomically ({len(new_records)} record(s)).", flush=True)
        else:
            _hf_call_with_backoff(api.upload_file, path_or_fileobj=tmp_db_path, path_in_repo=db_filename, repo_id=repo_id, repo_type=repo_type, label="HF db.json")
            if manifest_ready:
                _hf_call_with_backoff(api.upload_file, path_or_fileobj=tmp_m_path, path_in_repo="manifest.json", repo_id=repo_id, repo_type=repo_type, label="HF manifest.json")
            _hf_call_with_backoff(api.upload_file, path_or_fileobj=tmp_html_path, path_in_repo=html_filename, repo_id=repo_id, repo_type=repo_type, label="HF index.html")
            print(f"[✓] [HF] Updated '{db_filename}' with {len(new_records)} record(s).", flush=True)
    finally:
        for p in (tmp_db_path, tmp_m_path, tmp_html_path):
            if os.path.exists(p):
                os.remove(p)


def upload_to_hf(
    filepath: str,
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
) -> dict:
    """Uploads a single file disguised as .dat and updates db.json + index.html."""
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    path_in_repo = path_in_repo if path_in_repo is not None else os.getenv("HF_FOLDER", "")

    if not token:
        raise ValueError("HF_TOKEN is required for Hugging Face upload.")
    if not repo_id:
        raise ValueError("HF_REPO is required for Hugging Face upload.")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    original_filename = os.path.basename(filepath)
    file_id, disguised_filename = generate_disguised_name(filepath)
    folder = path_in_repo.strip("/") if path_in_repo else ""
    remote_path = f"{folder}/{disguised_filename}" if folder else disguised_filename

    api = HfApi(token=token)
    start_time = time.time()
    _hf_call_with_backoff(api.upload_file, path_or_fileobj=filepath, path_in_repo=remote_path, repo_id=repo_id, repo_type=repo_type, label=f"HF {original_filename}")
    elapsed = time.time() - start_time
    file_mb = round(os.path.getsize(filepath) / (1024 * 1024), 2)
    print(f"[✓] [HF] Uploaded '{original_filename}' ({file_mb:.2f} MB in {elapsed:.1f}s)", flush=True)

    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    new_record = {
        "id": file_id,
        "original_name": original_filename,
        "disguised_name": disguised_filename,
        "path": remote_path,
        "size_mb": file_mb,
        "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}",
        "download_url": f"{worker_url}/?repo={repo_id}&file={remote_path}&name={urllib.parse.quote(original_filename)}",
        "uploaded_at": _utc_iso(),
    }
    _update_remote_indexes(api, repo_id, repo_type, token, folder, [new_record])
    return new_record


def package_bundle_into_zip(
    zip_output_path: str,
    audio_path: str = None,
    cover_path: str = None,
    subtitles_path: str = None,
    timeline_path: str = None,
    extra_files: list = None,
    series_title: str = "",
    chapter_range: str = "",
    video_path: str = None,
) -> str:
    """Packages audio, cover, subtitles (.json/.srt/.lrc), and timeline into a compact ZIP archive."""
    os.makedirs(os.path.dirname(os.path.abspath(zip_output_path)), exist_ok=True)
    added_files = []
    start_ch, end_ch = _parse_chapter_bounds(chapter_range)

    with zipfile.ZipFile(zip_output_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in [audio_path, cover_path, subtitles_path, timeline_path, video_path]:
            if p and os.path.exists(p):
                arc = os.path.basename(p)
                if arc not in added_files:
                    zf.write(p, arcname=arc)
                    added_files.append(arc)

        anchor = audio_path or video_path
        if anchor:
            base = os.path.splitext(anchor)[0]
            for ext in [".srt", ".lrc", ".txt"]:
                for cand in [f"{base}_subtitles{ext}", f"{base}{ext}"]:
                    if os.path.exists(cand):
                        arc = os.path.basename(cand)
                        if arc not in added_files:
                            zf.write(cand, arcname=arc)
                            added_files.append(arc)

        if extra_files:
            for ef in extra_files:
                if ef and os.path.exists(ef):
                    arc = os.path.basename(ef)
                    if arc not in added_files:
                        zf.write(ef, arcname=arc)
                        added_files.append(arc)

        manifest_meta = {
            "series": series_title,
            "chapter_range": chapter_range,
            "start_chapter": start_ch,
            "end_chapter": end_ch,
            "total_chapters": (end_ch - start_ch + 1) if (start_ch is not None and end_ch is not None) else len(added_files),
            "created_at": _utc_iso(),
            "files": added_files,
        }
        zf.writestr("manifest.json", json.dumps(manifest_meta, indent=2))

    return zip_output_path


def fetch_hf_db_records(novel_name: str = None, repo_id: str = None, token: str = None) -> list:
    """Fetches remote database records from Hugging Face dataset."""
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    if not repo_id or hf_hub_download is None:
        return []

    db_candidates = []
    if novel_name:
        db_candidates.append(f"{novel_name.strip()}/db.json")
    db_candidates.append("db.json")

    api = HfApi(token=token) if token and HfApi else None
    if api:
        try:
            repo_files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            novel_lower = novel_name.lower().strip() if novel_name else ""
            for rf in repo_files:
                if rf.endswith("db.json") and novel_lower in rf.lower() and rf not in db_candidates:
                    db_candidates.insert(0, rf)
        except Exception:
            pass

    records = []
    seen_ids = set()
    for cand in db_candidates:
        try:
            p = hf_hub_download(repo_id=repo_id, filename=cand, repo_type="dataset", token=token)
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
                if isinstance(d, list):
                    for r in d:
                        rid = r.get("id") or r.get("path")
                        if rid and rid not in seen_ids:
                            seen_ids.add(rid)
                            records.append(r)
        except Exception:
            continue
    return records


def analyze_chapter_coverage(
    records: list,
    novel_name: str = None,
    target_start: int = None,
    target_end: int = None,
) -> dict:
    """Analyzes Hugging Face db.json records to identify covered vs missing chapter spans."""
    if target_start is None or target_end is None:
        return {
            "is_complete": True,
            "covered_chapters": [],
            "missing_chapters": [],
            "missing_spans": [],
            "usable_records": [],
        }

    target_set = set(range(target_start, target_end + 1))
    clean_novel = re.sub(r"[\s_-]+", "", novel_name.lower()) if novel_name else ""
    covered_set = set()
    usable_records = []

    for r in records:
        orig = r.get("original_name", "")
        orig_lower = orig.lower()
        role = r.get("role", "")

        if clean_novel:
            r_series = re.sub(r"[\s_-]+", "", r.get("series", "").lower())
            orig_clean = re.sub(r"[\s_-]+", "", orig_lower)
            path_clean = re.sub(r"[\s_-]+", "", r.get("path", "").lower())
            if clean_novel not in r_series and clean_novel not in orig_clean and clean_novel not in path_clean:
                continue

        if "_master_" in orig_lower:
            continue

        r_covered = set()
        if isinstance(r.get("chapters"), list) and r["chapters"]:
            r_covered = set(r["chapters"])
        elif r.get("start_chapter") is not None and r.get("end_chapter") is not None:
            r_covered = set(range(int(r["start_chapter"]), int(r["end_chapter"]) + 1))
        else:
            m_range = re.search(r"Chapters?\s*(\d+)[-_](\d+)", orig, re.I)
            if m_range:
                r_covered = set(range(int(m_range.group(1)), int(m_range.group(2)) + 1))
            else:
                m_single = re.search(r"Chapter\s*(\d+)", orig, re.I)
                if m_single:
                    r_covered = {int(m_single.group(1))}

        is_valid_asset = role in ("chapter_audio", "chapter_zip", "audio") or orig_lower.endswith(
            (".opus", ".mp3", ".m4a", ".wav", ".zip")
        )
        if is_valid_asset and r_covered:
            overlap = target_set.intersection(r_covered)
            if overlap:
                covered_set.update(overlap)
                if r not in usable_records:
                    usable_records.append(r)

    missing_set = target_set - covered_set
    missing_spans = []
    if missing_set:
        sorted_missing = sorted(list(missing_set))
        span_start = sorted_missing[0]
        prev = sorted_missing[0]
        for ch in sorted_missing[1:]:
            if ch == prev + 1:
                prev = ch
            else:
                missing_spans.append((span_start, prev))
                span_start = ch
                prev = ch
        missing_spans.append((span_start, prev))

    return {
        "is_complete": len(missing_set) == 0,
        "covered_chapters": sorted(list(covered_set)),
        "missing_chapters": sorted(list(missing_set)),
        "missing_spans": missing_spans,
        "usable_records": usable_records,
    }


def _build_bundle_entries(
    *,
    audio_path: str = None,
    cover_path: str = None,
    subtitles_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    timeline_path: str = None,
    chapter_range: str = "",
    series_title: str = "",
    folder: str = "",
    repo_id: str = "ausable14/DB",
    worker_url: str = "https://dl.e-ux.workers.dev",
    extra_meta: dict = None,
) -> tuple[dict, list, list]:
    """Builds disguised HF CommitOperationAdd ops + db records for one chapter/release bundle."""
    items = []
    if audio_path and os.path.exists(audio_path):
        items.append(("audio", audio_path))
    if cover_path and os.path.exists(cover_path):
        items.append(("cover", cover_path))
    if srt_path and os.path.exists(srt_path):
        items.append(("srt", srt_path))
    if lrc_path and os.path.exists(lrc_path):
        items.append(("lrc", lrc_path))
    if subtitles_path and os.path.exists(subtitles_path):
        items.append(("subtitles", subtitles_path))
    if timeline_path and os.path.exists(timeline_path):
        items.append(("timeline", timeline_path))

    start_ch, end_ch = _parse_chapter_bounds(chapter_range)
    records_by_role = {}
    new_records = []
    file_entries = []
    seen_remote_paths = set()

    for role, fpath in items:
        orig_name = os.path.basename(fpath)
        fid, disg_name = generate_disguised_name(fpath)
        remote_path = f"{folder}/{disg_name}" if folder else disg_name
        file_mb = round(os.path.getsize(fpath) / (1024 * 1024), 2)

        if remote_path not in seen_remote_paths:
            seen_remote_paths.add(remote_path)
            file_entries.append((role, orig_name, fpath, remote_path, file_mb))

        rec = {
            "id": fid,
            "role": "chapter_audio" if role == "audio" else role,
            "original_name": orig_name,
            "disguised_name": disg_name,
            "path": remote_path,
            "size_mb": file_mb,
            "series": series_title,
            "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}",
            "download_url": f"{worker_url}/?repo={repo_id}&file={remote_path}&name={urllib.parse.quote(orig_name)}",
            "uploaded_at": _utc_iso(),
        }
        if role == "audio" and start_ch is not None and end_ch is not None:
            rec.update({
                "chapter_range": chapter_range,
                "start_chapter": start_ch,
                "end_chapter": end_ch,
                "chapters_count": end_ch - start_ch + 1,
                "chapters": list(range(start_ch, end_ch + 1)),
            })
        if role == "audio" and isinstance(extra_meta, dict):
            for mk, mv in extra_meta.items():
                if mv is not None and mk not in rec:
                    rec[mk] = mv
        records_by_role[role] = rec
        new_records.append(rec)

    return records_by_role, new_records, file_entries


def upload_bundles_batch_to_hf(
    bundles: list[dict],
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
    series_title: str = "",
    defer_index: bool = False,
    max_files_per_commit: int = 120,
) -> list[dict]:
    """
    Uploads multiple chapter bundles into batched atomic HF commits (up to
    `max_files_per_commit` files per commit) to eliminate per-chapter commit spam
    and stay well under Hugging Face rate limits.
    """
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    path_in_repo = path_in_repo if path_in_repo is not None else os.getenv("HF_FOLDER", "")
    if not token:
        raise ValueError("HF_TOKEN is required for Hugging Face upload.")
    if not bundles:
        return []
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    folder = path_in_repo.strip("/") if path_in_repo else (series_title.strip() if series_title else "")
    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    api = HfApi(token=token)

    all_records = []
    pending_ops = []
    seen_remote_paths = set()
    st_all = time.time()

    for b in bundles:
        _, recs, entries = _build_bundle_entries(
            audio_path=b.get("audio_path"),
            cover_path=b.get("cover_path"),
            subtitles_path=b.get("subtitles_path"),
            srt_path=b.get("srt_path"),
            lrc_path=b.get("lrc_path"),
            timeline_path=b.get("timeline_path"),
            chapter_range=str(b.get("chapter_range") or ""),
            series_title=b.get("series_title") or series_title,
            folder=folder,
            repo_id=repo_id,
            worker_url=worker_url,
            extra_meta=b.get("extra_meta"),
        )
        all_records.extend(recs)
        for role, orig_name, fpath, remote_path, file_mb in entries:
            if remote_path in seen_remote_paths:
                continue
            seen_remote_paths.add(remote_path)
            if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
                pending_ops.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=fpath))
            else:
                _hf_call_with_backoff(api.upload_file, path_or_fileobj=fpath, path_in_repo=remote_path, repo_id=repo_id, repo_type=repo_type, label=f"HF {role}")

    if pending_ops:
        chunk_sz = max(1, int(max_files_per_commit or 120))
        total_chunks = (len(pending_ops) + chunk_sz - 1) // chunk_sz
        for c_idx in range(0, len(pending_ops), chunk_sz):
            batch_ops = pending_ops[c_idx : c_idx + chunk_sz]
            part_no = (c_idx // chunk_sz) + 1
            msg = f"Upload {series_title or 'Audiobook'} chapter batch {part_no}/{total_chunks} ({len(bundles)} chapters, {len(batch_ops)} files)"
            _hf_commit_operations(api, repo_id, repo_type, batch_ops, msg)
        print(f"[✓] [HF] Batched upload: {len(bundles)} chapter(s), {len(pending_ops)} file(s) in {total_chunks} commit(s) ({time.time() - st_all:.1f}s)", flush=True)

    if all_records and not defer_index:
        _update_remote_indexes(api, repo_id, repo_type, token, folder, all_records)

    return all_records


def upload_bundle_to_hf(
    video_path: str = None,
    cover_path: str = None,
    audio_path: str = None,
    subtitles_path: str = None,
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
    series_title: str = "",
    chapter_range: str = "",
    timeline_path: str = None,
    srt_path: str = None,
    lrc_path: str = None,
    package_as_zip: bool = False,
    extra_files: list = None,
    defer_index: bool = False,
    extra_meta: dict = None,
) -> dict:
    """
    Uploads the complete audio release bundle to Hugging Face dataset repo in a single
    batched db.json update.
    By default (`package_as_zip=False`), uploads individual playable files (`audio`, `cover`,
    `srt`, `lrc`, `subtitles`, `timeline`) so novels-stream-web syncs them directly.
    """
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    path_in_repo = path_in_repo if path_in_repo is not None else os.getenv("HF_FOLDER", "")

    if not token:
        raise ValueError("HF_TOKEN is required for Hugging Face upload.")
    if not repo_id:
        raise ValueError("HF_REPO is required for Hugging Face upload.")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    anchor = audio_path or video_path
    if anchor:
        base = os.path.splitext(anchor)[0].replace("_youtube", "")
        if not cover_path or not os.path.exists(cover_path):
            for cand in [
                f"{base}_cover.webp",
                f"{base}_cover.jpg",
                f"{base}_thumb.webp",
                f"{base}_thumb.jpg",
                f"{base}.webp",
                f"{base}.jpg",
                "novel/cover.webp",
                "novel/cover.jpg",
                "cover.webp",
                "cover.jpg",
            ]:
                if os.path.exists(cand):
                    cover_path = cand
                    break
        if not subtitles_path or not os.path.exists(subtitles_path):
            for cand in [f"{base}_subtitles.json", f"{base}.json"]:
                if os.path.exists(cand):
                    subtitles_path = cand
                    break
        if not srt_path or not os.path.exists(srt_path):
            for cand in [f"{base}_subtitles.srt", f"{base}.srt"]:
                if os.path.exists(cand):
                    srt_path = cand
                    break
        if not lrc_path or not os.path.exists(lrc_path):
            for cand in [f"{base}_subtitles.lrc", f"{base}.lrc"]:
                if os.path.exists(cand):
                    lrc_path = cand
                    break
        if not timeline_path or not os.path.exists(timeline_path):
            for cand in [f"{base}_timeline.json", f"{base}_timeline.txt"]:
                if os.path.exists(cand):
                    timeline_path = cand
                    break

    if not chapter_range and anchor:
        m_r = re.search(r"Chapters?\s*(\d+[-_]\d+|\d+)", anchor, re.I)
        if m_r:
            chapter_range = m_r.group(1).replace("_", "-")

    start_ch, end_ch = _parse_chapter_bounds(chapter_range)
    folder = path_in_repo.strip("/") if path_in_repo else (series_title.strip() if series_title else "")
    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    api = HfApi(token=token)
    clean_series = re.sub(r'[\/\\:\*\?"<>\|]', "_", series_title).strip() or "Novel"

    if package_as_zip:
        zip_range_tag = f"Chapters {chapter_range}" if chapter_range else "Compilation"
        zip_filename = f"{clean_series} - {zip_range_tag}.zip"
        zip_local_path = os.path.abspath(zip_filename)
        package_bundle_into_zip(
            zip_output_path=zip_local_path,
            audio_path=audio_path,
            cover_path=cover_path,
            subtitles_path=subtitles_path,
            timeline_path=timeline_path,
            extra_files=extra_files,
            series_title=series_title,
            chapter_range=chapter_range,
        )
        zip_fid, zip_disg = generate_disguised_name(zip_local_path)
        remote_zip_path = f"{folder}/{zip_disg}" if folder else zip_disg
        zip_mb = round(os.path.getsize(zip_local_path) / (1024 * 1024), 2)
        api.upload_file(path_or_fileobj=zip_local_path, path_in_repo=remote_zip_path, repo_id=repo_id, repo_type=repo_type)

        zip_record = {
            "id": zip_fid,
            "role": "chapter_zip",
            "original_name": zip_filename,
            "disguised_name": zip_disg,
            "path": remote_zip_path,
            "size_mb": zip_mb,
            "series": series_title,
            "chapter_range": chapter_range,
            "start_chapter": start_ch,
            "end_chapter": end_ch,
            "chapters_count": (end_ch - start_ch + 1) if (start_ch is not None and end_ch is not None) else None,
            "chapters": list(range(start_ch, end_ch + 1)) if (start_ch is not None and end_ch is not None) else [],
            "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_zip_path}",
            "download_url": f"{worker_url}/?repo={repo_id}&file={remote_zip_path}&name={urllib.parse.quote(zip_filename)}",
            "uploaded_at": _utc_iso(),
        }
        new_records = [zip_record]
        records_by_role = {"chapter_zip": zip_record}
        if cover_path and os.path.exists(cover_path):
            cov_orig = os.path.basename(cover_path)
            cov_fid, cov_disg = generate_disguised_name(cover_path)
            remote_cov_path = f"{folder}/{cov_disg}" if folder else cov_disg
            cov_mb = round(os.path.getsize(cover_path) / (1024 * 1024), 2)
            api.upload_file(path_or_fileobj=cover_path, path_in_repo=remote_cov_path, repo_id=repo_id, repo_type=repo_type)
            cov_rec = {
                "id": cov_fid,
                "role": "cover",
                "original_name": cov_orig,
                "disguised_name": cov_disg,
                "path": remote_cov_path,
                "size_mb": cov_mb,
                "series": series_title,
                "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_cov_path}",
                "download_url": f"{worker_url}/?repo={repo_id}&file={remote_cov_path}&name={urllib.parse.quote(cov_orig)}",
                "uploaded_at": _utc_iso(),
            }
            new_records.append(cov_rec)
            records_by_role["cover"] = cov_rec
        _update_remote_indexes(api, repo_id, repo_type, token, folder, new_records)
        records_by_role["all"] = new_records
        return records_by_role

    # Standard Audio-First Individual Assets Upload (novels-stream-web native compatible)
    records_by_role, new_records, file_entries = _build_bundle_entries(
        audio_path=audio_path,
        cover_path=cover_path,
        subtitles_path=subtitles_path,
        srt_path=srt_path,
        lrc_path=lrc_path,
        timeline_path=timeline_path,
        chapter_range=chapter_range,
        series_title=series_title,
        folder=folder,
        repo_id=repo_id,
        worker_url=worker_url,
        extra_meta=extra_meta,
    )

    print(f"\n[HF] Uploading audio bundle ({len(file_entries)} files) to '{repo_id}/{folder}':", flush=True)
    for role, orig_name, _, _, _ in file_entries:
        print(f"  • {role.upper()}: {orig_name}", flush=True)

    commit_ops = []
    st_all = time.time()
    for role, orig_name, fpath, remote_path, file_mb in file_entries:
        if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
            commit_ops.append(CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=fpath))
            print(f"  • Queued [{role.upper()}] '{orig_name}' ({file_mb:.2f} MB) -> {remote_path}", flush=True)
        else:
            st = time.time()
            _hf_call_with_backoff(api.upload_file, path_or_fileobj=fpath, path_in_repo=remote_path, repo_id=repo_id, repo_type=repo_type, label=f"HF {role}")
            elapsed = time.time() - st
            print(f"[✓] [HF] [{role.upper()}] '{orig_name}' ({file_mb:.2f} MB in {elapsed:.1f}s)", flush=True)

    if commit_ops:
        _hf_commit_operations(
            api,
            repo_id,
            repo_type,
            commit_ops,
            f"Upload {series_title or 'Audiobook'} {chapter_range or ''} ({len(commit_ops)} files)".strip(),
        )
        print(f"[✓] [HF] Committed {len(commit_ops)} bundle files in 1 atomic commit ({time.time() - st_all:.1f}s)", flush=True)

    if new_records and not defer_index:
        _update_remote_indexes(api, repo_id, repo_type, token, folder, new_records)

    records_by_role["all"] = new_records
    return records_by_role


def upload_series_covers_to_hf(
    series_title: str,
    cover_path: str = None,
    poster_path: str = None,
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
) -> dict:
    """
    Uploads series-level cover (`cover.webp`) and hero poster (`poster.webp`) to the HF
    novel folder and updates `<Novel>/db.json` with proper URLs and metadata so NovelsStream
    syncs them onto the novel series card and hero header.
    """
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    folder = (path_in_repo if path_in_repo is not None else series_title).strip("/")
    if not token:
        raise ValueError("HF_TOKEN is required for Hugging Face upload.")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    api = HfApi(token=token)
    uploaded = {}
    new_records = []

    for role, fpath, target_name in [
        ("series_cover", cover_path, os.path.basename(cover_path) if cover_path else "cover.webp"),
        ("series_poster", poster_path, os.path.basename(poster_path) if poster_path else "poster.webp"),
    ]:
        if not fpath or not os.path.exists(fpath):
            continue
        fid, disg_name = generate_disguised_name(fpath)
        remote_path = f"{folder}/{disg_name}" if folder else disg_name
        file_mb = round(os.path.getsize(fpath) / (1024 * 1024), 2)
        _hf_call_with_backoff(api.upload_file, path_or_fileobj=fpath, path_in_repo=remote_path, repo_id=repo_id, repo_type=repo_type, label=f"HF {role}")
        rec = {
            "id": fid,
            "role": role,
            "original_name": target_name,
            "disguised_name": disg_name,
            "path": remote_path,
            "size_mb": file_mb,
            "series": series_title,
            "image_format": os.path.splitext(target_name)[1].lower().lstrip(".") or "webp",
            "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}",
            "download_url": f"{worker_url}/?repo={repo_id}&file={remote_path}&name={urllib.parse.quote(target_name)}",
            "uploaded_at": _utc_iso(),
        }
        uploaded[role] = rec
        new_records.append(rec)
        print(f"[✓] [HF] [{role.upper()}] '{target_name}' -> {remote_path} ({file_mb:.2f} MB)", flush=True)

    if new_records:
        _update_remote_indexes(api, repo_id, repo_type, token, folder, new_records)

    return uploaded


def purge_novel_chapters_on_hf(
    novel_name: str,
    repo_id: str = None,
    token: str = None,
    repo_type: str = "dataset",
    keep_series_assets: bool = True,
    max_deletes_per_commit: int = 250,
) -> dict:
    """
    Removes all uploaded chapter blobs and chapter records inside `<novel_name>/` on HF
    while optionally preserving `series_cover`, `series_poster`, `index.html`, and `db.json`.
    """
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    folder = (novel_name or "").strip().strip("/")
    if not folder:
        raise ValueError("novel_name must be a non-empty folder name.")
    if not token:
        raise ValueError("HF_TOKEN is required for Hugging Face purge.")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    api = HfApi(token=token)
    db_filename = f"{folder}/db.json"
    existing_records = []
    try:
        db_local = _hf_call_with_backoff(
            hf_hub_download,
            repo_id=repo_id,
            filename=db_filename,
            repo_type=repo_type,
            token=token,
            force_download=True,
            label="HF dl db.json for purge",
        )
        with open(db_local, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        if isinstance(loaded, list):
            existing_records = loaded
    except Exception:
        existing_records = []

    kept_records = []
    kept_paths = {db_filename, f"{folder}/index.html"}
    if keep_series_assets:
        for rec in existing_records:
            if isinstance(rec, dict) and rec.get("role") in ("series_cover", "series_poster"):
                kept_records.append(rec)
                if rec.get("path"):
                    kept_paths.add(rec["path"])

    all_files = _hf_call_with_backoff(api.list_repo_files, repo_id=repo_id, repo_type=repo_type, label="HF list_repo_files")
    delete_paths = sorted(p for p in all_files if p.startswith(f"{folder}/") and p not in kept_paths)

    tmp_db_path = f"tmp_purge_db_{os.getpid()}_{int(time.time())}.json"
    try:
        with open(tmp_db_path, "w", encoding="utf-8") as f:
            json.dump(kept_records, f, indent=2, ensure_ascii=False)
        if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
            _hf_commit_operations(
                api,
                repo_id,
                repo_type,
                [CommitOperationAdd(path_in_repo=db_filename, path_or_fileobj=tmp_db_path)],
                f"Clear chapter records in {folder}/db.json (kept {len(kept_records)} series asset(s))",
            )
        else:
            _hf_call_with_backoff(api.upload_file, path_or_fileobj=tmp_db_path, path_in_repo=db_filename, repo_id=repo_id, repo_type=repo_type, label="HF reset db.json")
    finally:
        if os.path.exists(tmp_db_path):
            os.remove(tmp_db_path)

    commits = 0
    chunk_sz = max(1, int(max_deletes_per_commit or 250))
    if delete_paths:
        if CommitOperationDelete is not None and callable(getattr(api, "create_commit", None)):
            total_chunks = (len(delete_paths) + chunk_sz - 1) // chunk_sz
            for idx in range(0, len(delete_paths), chunk_sz):
                chunk = delete_paths[idx : idx + chunk_sz]
                part_no = (idx // chunk_sz) + 1
                ops = [CommitOperationDelete(path_in_repo=p) for p in chunk]
                _hf_commit_operations(
                    api,
                    repo_id,
                    repo_type,
                    ops,
                    f"Purge {folder} chapter blobs batch {part_no}/{total_chunks} ({len(chunk)} files)",
                )
                commits += 1
        else:
            for p in delete_paths:
                _hf_call_with_backoff(api.delete_file, path_in_repo=p, repo_id=repo_id, repo_type=repo_type, label=f"HF delete {os.path.basename(p)}")
                commits += 1

    print(f"[✓] [HF] Purged {len(delete_paths)} chapter file(s) from '{folder}/' in {commits} commit(s); kept {len(kept_records)} series record(s).", flush=True)
    return {"novel": folder, "kept_records": len(kept_records), "deleted_files": len(delete_paths), "commits": commits}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upload or purge files in Hugging Face dataset repo.")
    parser.add_argument("file", nargs="?", help="File to upload")
    parser.add_argument("--repo", default=os.getenv("HF_REPO", "ausable14/DB"), help="HF Repo ID")
    parser.add_argument("--folder", default=os.getenv("HF_FOLDER", ""), help="Folder path inside repo")
    parser.add_argument("--purge-chapters", metavar="NOVEL", help="Delete all uploaded chapter blobs and chapter records inside NOVEL/ on HF while keeping series cover/poster")
    args = parser.parse_args()

    if args.purge_chapters:
        res = purge_novel_chapters_on_hf(args.purge_chapters, repo_id=args.repo)
        print(json.dumps(res, indent=2))
    elif args.file:
        record = upload_to_hf(args.file, repo_id=args.repo, path_in_repo=args.folder)
        print(json.dumps(record, indent=2))
    else:
        parser.error("Provide a file to upload or --purge-chapters NOVEL")
