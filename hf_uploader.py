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
import shutil
import struct
import tempfile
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
        function sliceUrl(zipUrl, entry) {
            try {
                const u = new URL(zipUrl);
                u.searchParams.set('offset', String(entry.offset));
                u.searchParams.set('length', String(entry.length));
                u.searchParams.set('name', entry.original_name);
                return u.toString();
            } catch (e) {
                return zipUrl;
            }
        }
        function toggleEntries(idx) {
            const box = document.getElementById('zip-entries-' + idx);
            if (!box) return;
            box.style.display = (box.style.display === 'none' || !box.style.display) ? 'block' : 'none';
        }
        function renderFiles(files, forceExpand) {
            const listEl = document.getElementById('file-list');
            if (files.length === 0) {
                listEl.innerHTML = '<div class="empty-state">No matching files found.</div>';
                return;
            }
            listEl.innerHTML = files.map((file, idx) => {
                const dateStr = file.uploaded_at ? new Date(file.uploaded_at).toLocaleDateString() : '';
                const entries = Array.isArray(file.entries) ? file.entries : [];
                const audioEntries = entries.filter(e => e.role === 'chapter_audio' || e.role === 'audio');
                let subListHtml = '';
                if (audioEntries.length > 0) {
                    const rows = audioEntries.map(ae => {
                        const aUrl = sliceUrl(file.download_url, ae);
                        const ch = ae.chapter;
                        const subs = entries.filter(e => e.chapter === ch && (e.role === 'srt' || e.role === 'lrc' || e.role === 'subtitles' || e.role === 'cover'));
                        const miniLinks = subs.map(se => `<a class="btn" style="padding:0.25rem 0.55rem;font-size:0.75rem;" href="${sliceUrl(file.download_url, se)}&download=true" download="${escapeHtml(se.original_name)}">${escapeHtml(se.role.toUpperCase())}</a>`).join(' ');
                        const mb = (ae.length / (1024 * 1024)).toFixed(2);
                        return `<div style="display:flex;justify-content:space-between;align-items:center;gap:0.6rem;padding:0.45rem 0;border-top:1px solid var(--border-color);flex-wrap:wrap;">
                            <span style="font-size:0.85rem;color:var(--text-main);word-break:break-all;">${escapeHtml(ae.original_name)} <span style="color:var(--text-dim);">(${mb} MB)</span></span>
                            <span style="display:flex;gap:0.35rem;flex-wrap:wrap;">
                                <a class="btn btn-primary" style="padding:0.25rem 0.65rem;font-size:0.75rem;" href="${aUrl}&download=true" download="${escapeHtml(ae.original_name)}">⬇️ Audio</a>
                                ${miniLinks}
                            </span>
                        </div>`;
                    }).join('');
                    subListHtml = `<div id="zip-entries-${idx}" style="display:${forceExpand ? 'block' : 'none'};margin-top:0.85rem;">${rows}</div>`;
                }
                const chBtn = audioEntries.length > 0
                    ? `<button class="btn" onclick="toggleEntries(${idx})">📖 Chapters (${audioEntries.length})</button>`
                    : '';
                return `
                    <div class="file-card" style="flex-direction:column;align-items:stretch;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:1rem;flex-wrap:wrap;">
                            <div class="file-info">
                                <div class="file-name">${escapeHtml(file.original_name)}</div>
                                <div class="file-meta">
                                    <span>📦 ${file.size_mb} MB</span>
                                    ${audioEntries.length ? `<span>🗂️ ${audioEntries.length} chapters</span>` : ''}
                                    <span>📅 ${dateStr}</span>
                                </div>
                            </div>
                            <div class="file-actions">
                                ${chBtn}
                                <button class="btn btn-primary" onclick="downloadFile('${file.download_url}', '${escapeHtml(file.original_name)}')">⬇️ Download</button>
                                <button class="btn" onclick="copyAria2('${file.download_url}', '${escapeHtml(file.original_name)}')">⚡ aria2</button>
                            </div>
                        </div>
                        ${subListHtml}
                    </div>`;
            }).join('');
        }
        function filterFiles() {
            const q = document.getElementById('search').value.toLowerCase().trim();
            if (!q) {
                renderFiles(allFiles, false);
                return;
            }
            const matched = allFiles.filter(f =>
                f.original_name.toLowerCase().includes(q) ||
                (Array.isArray(f.entries) && f.entries.some(e => (e.original_name || '').toLowerCase().includes(q)))
            );
            renderFiles(matched, true);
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


def _update_remote_indexes(api, repo_id: str, repo_type: str, token: str, folder: str, new_records: list, remove_paths: set = None):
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

    if remove_paths:
        db_records = [r for r in db_records if not (isinstance(r, dict) and r.get("path") in remove_paths)]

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


def _zip_local_payload_offset(fp, header_offset: int) -> int:
    """Reads the actual PK\\x03\\x04 local header to compute the exact raw payload byte offset."""
    fp.seek(header_offset)
    hdr = fp.read(30)
    if len(hdr) < 30 or hdr[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP local file header at offset {header_offset}")
    fname_len, extra_len = struct.unpack("<HH", hdr[26:30])
    return header_offset + 30 + fname_len + extra_len


def package_chapters_bundle_into_zip(
    zip_output_path: str,
    bundles: list[dict],
    series_title: str = "",
    chapter_range: str = "",
) -> tuple[str, list[dict]]:
    """
    Packs multiple chapter bundles (audio, cover, subtitles JSON/SRT/LRC, timeline) into
    a single uncompressed ZIP_STORED archive so individual chapters can be streamed and
    downloaded directly via HTTP Range byte-offset slices without extracting the ZIP.
    Returns `(zip_output_path, entries_meta)`.
    """
    os.makedirs(os.path.dirname(os.path.abspath(zip_output_path)) or ".", exist_ok=True)
    added_arcs = set()
    added_arc_sources = {}
    pending_meta = []

    with zipfile.ZipFile(zip_output_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for b in bundles:
            b_range = str(b.get("chapter_range") or "")
            s_ch, e_ch = _parse_chapter_bounds(b_range)
            extra_meta = b.get("extra_meta") if isinstance(b.get("extra_meta"), dict) else {}
            ch_num = s_ch
            ch_end = e_ch if (s_ch is not None and e_ch is not None and int(e_ch) > int(s_ch)) else None
            for role, key in (
                ("chapter_audio", "audio_path"),
                ("cover", "cover_path"),
                ("subtitles", "subtitles_path"),
                ("timeline", "timeline_path"),
                ("srt", "srt_path"),
                ("lrc", "lrc_path"),
            ):
                fpath = b.get(key)
                if not fpath or not os.path.exists(fpath):
                    continue
                abs_fpath = os.path.abspath(fpath)
                arc = os.path.basename(fpath)
                if arc in added_arcs:
                    prev_abs, prev_ch, _ = added_arc_sources.get(arc, ("", None, ""))
                    if role == "chapter_audio" and ch_num is not None and prev_ch is not None and int(ch_num) != int(prev_ch):
                        if abs_fpath == prev_abs:
                            raise ValueError(
                                f"Audio file collision in ZIP bundle for Chapters {prev_ch} and {ch_num}: {fpath}"
                            )
                        stem, ext = os.path.splitext(arc)
                        cand = f"Chapter {int(ch_num)} - {stem}{ext}"
                        idx = 2
                        while cand in added_arcs:
                            cand = f"Chapter {int(ch_num)} ({idx}) - {stem}{ext}"
                            idx += 1
                        arc = cand
                    else:
                        continue
                added_arcs.add(arc)
                added_arc_sources[arc] = (abs_fpath, ch_num, role)
                zf.write(fpath, arcname=arc)
                entry_rec = {
                    "original_name": arc,
                    "role": role,
                    "length": os.path.getsize(fpath),
                }
                if ch_num is not None:
                    entry_rec["chapter"] = int(ch_num)
                    if ch_end is not None:
                        entry_rec["start_chapter"] = int(ch_num)
                        entry_rec["end_chapter"] = int(ch_end)
                if role == "chapter_audio":
                    if extra_meta.get("duration_sec") is not None:
                        entry_rec["duration_sec"] = extra_meta["duration_sec"]
                    if extra_meta.get("source_part") is not None:
                        entry_rec["source_part"] = extra_meta["source_part"]
                    if extra_meta.get("stitched"):
                        entry_rec["stitched"] = True
                pending_meta.append(entry_rec)

    entries_meta = []
    with zipfile.ZipFile(zip_output_path, "r") as zf_r, open(zip_output_path, "rb") as fp:
        for em in pending_meta:
            zinfo = zf_r.getinfo(em["original_name"])
            em["offset"] = _zip_local_payload_offset(fp, zinfo.header_offset)
            em["length"] = zinfo.file_size
            entries_meta.append(em)

    ch_set = set()
    for em in entries_meta:
        if em.get("start_chapter") is not None and em.get("end_chapter") is not None:
            ch_set.update(range(int(em["start_chapter"]), int(em["end_chapter"]) + 1))
        elif em.get("chapter") is not None:
            ch_set.add(int(em["chapter"]))
    ch_list = sorted(ch_set)
    start_ch = ch_list[0] if ch_list else _parse_chapter_bounds(chapter_range)[0]
    end_ch = ch_list[-1] if ch_list else _parse_chapter_bounds(chapter_range)[1]
    manifest_meta = {
        "series": series_title,
        "chapter_range": chapter_range or (f"{start_ch}-{end_ch}" if start_ch is not None else ""),
        "start_chapter": start_ch,
        "end_chapter": end_ch,
        "chapters": ch_list,
        "archive_format": "zip_stored",
        "created_at": _utc_iso(),
        "entries": entries_meta,
    }
    with zipfile.ZipFile(zip_output_path, "a", compression=zipfile.ZIP_STORED, allowZip64=True) as zf_a:
        zf_a.writestr("manifest.json", json.dumps(manifest_meta, indent=2, ensure_ascii=False))

    return zip_output_path, entries_meta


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
    """Packages audio, cover, subtitles (.json/.srt/.lrc), and timeline into a ZIP_STORED archive."""
    os.makedirs(os.path.dirname(os.path.abspath(zip_output_path)), exist_ok=True)
    added_files = []
    start_ch, end_ch = _parse_chapter_bounds(chapter_range)

    with zipfile.ZipFile(zip_output_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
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


def _bundle_chapter_num(bundle: dict) -> int:
    s_ch, _ = _parse_chapter_bounds(str(bundle.get("chapter_range") or ""))
    if s_ch is not None:
        return s_ch
    ap = bundle.get("audio_path") or ""
    _, fn_s, _ = (None, *_parse_chapter_bounds(os.path.basename(ap)))
    return fn_s if fn_s is not None else 999999


def upload_zip_bundles_to_hf(
    bundles: list[dict],
    chapters_per_zip: int = 50,
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
    series_title: str = "",
    defer_index: bool = False,
    upload_telegram: bool = False,
    work_dir: str = None,
) -> list[dict]:
    """
    Packs sorted chapter bundles into uncompressed ZIP_STORED archives (`chapters_per_zip`
    chapters per ZIP), uploads each ZIP atomically to HF, optionally delivers each ZIP to
    Telegram, and returns clean `chapter_zip` db.json records with per-entry byte offsets.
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
    eff_series = series_title or folder or "Novel"
    clean_series = re.sub(r'[\/\\:\*\?"<>\|]', "_", eff_series).strip() or "Novel"
    worker_url = os.getenv("WORKER_URL", "https://dl.e-ux.workers.dev").rstrip("/")
    api = HfApi(token=token)

    sorted_bundles = sorted(bundles, key=_bundle_chapter_num)
    chunk_sz = max(1, int(chapters_per_zip or 50))
    zip_dir = work_dir or tempfile.mkdtemp(prefix="hf_zip_bundles_")
    os.makedirs(zip_dir, exist_ok=True)
    created_dir = work_dir is None

    zip_records = []
    try:
        for i in range(0, len(sorted_bundles), chunk_sz):
            chunk = sorted_bundles[i : i + chunk_sz]
            ch_nums = []
            for b in chunk:
                s_c, e_c = _parse_chapter_bounds(str(b.get("chapter_range") or ""))
                if s_c is not None and e_c is not None:
                    ch_nums.extend(range(s_c, e_c + 1))
            ch_nums = sorted(set(ch_nums))
            if ch_nums:
                ch_range = f"{ch_nums[0]}-{ch_nums[-1]}" if ch_nums[0] != ch_nums[-1] else str(ch_nums[0])
            else:
                ch_range = f"batch_{i // chunk_sz + 1}"

            zip_filename = f"{clean_series} - Chapters {ch_range}.zip"
            zip_local = os.path.join(zip_dir, zip_filename)
            st_z = time.time()
            _, entries_meta = package_chapters_bundle_into_zip(
                zip_output_path=zip_local,
                bundles=chunk,
                series_title=eff_series,
                chapter_range=ch_range,
            )
            packed_set = set()
            for em in (entries_meta or []):
                if not isinstance(em, dict) or em.get("role") != "chapter_audio":
                    continue
                em_s = em.get("start_chapter")
                em_e = em.get("end_chapter")
                if em_s is not None and em_e is not None and int(em_e) >= int(em_s):
                    packed_set.update(range(int(em_s), int(em_e) + 1))
                elif em.get("chapter") is not None:
                    packed_set.add(int(em["chapter"]))
            packed_chapters = sorted(packed_set)
            actual_ch_nums = packed_chapters or ch_nums
            if packed_chapters and ch_nums and set(packed_chapters) != set(ch_nums):
                missing_packed = sorted(set(ch_nums) - set(packed_chapters))
                print(
                    f"[!] Warning: ZIP archive '{zip_filename}' packed {len(packed_chapters)}/{len(ch_nums)} chapters "
                    f"(missing audio entries: {missing_packed})",
                    flush=True,
                )
            if actual_ch_nums:
                actual_range = (
                    f"{actual_ch_nums[0]}-{actual_ch_nums[-1]}"
                    if actual_ch_nums[0] != actual_ch_nums[-1]
                    else str(actual_ch_nums[0])
                )
            else:
                actual_range = ch_range
            if actual_range != ch_range:
                ch_range = actual_range
                zip_filename = f"{clean_series} - Chapters {ch_range}.zip"
                renamed_local = os.path.join(zip_dir, zip_filename)
                if renamed_local != zip_local:
                    os.replace(zip_local, renamed_local)
                    zip_local = renamed_local

            zip_fid, zip_disg = generate_disguised_name(zip_local)
            remote_path = f"{folder}/{zip_disg}" if folder else zip_disg
            zip_mb = round(os.path.getsize(zip_local) / (1024 * 1024), 2)

            if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
                op = CommitOperationAdd(path_in_repo=remote_path, path_or_fileobj=zip_local)
                _hf_commit_operations(
                    api,
                    repo_id,
                    repo_type,
                    [op],
                    f"Upload {eff_series} Chapters {ch_range} ZIP ({len(actual_ch_nums) or len(chunk)} chapters, {zip_mb:.2f} MB)",
                )
            else:
                _hf_call_with_backoff(api.upload_file, path_or_fileobj=zip_local, path_in_repo=remote_path, repo_id=repo_id, repo_type=repo_type, label=f"HF ZIP {ch_range}")
            print(f"[✓] [HF] Uploaded '{zip_filename}' ({len(actual_ch_nums) or len(chunk)} chs, {zip_mb:.2f} MB -> {remote_path} in {time.time() - st_z:.1f}s)", flush=True)

            dl_url = f"{worker_url}/?repo={repo_id}&file={remote_path}&name={urllib.parse.quote(zip_filename)}"
            zip_record = {
                "id": zip_fid,
                "role": "chapter_zip",
                "original_name": zip_filename,
                "disguised_name": zip_disg,
                "path": remote_path,
                "size_mb": zip_mb,
                "series": eff_series,
                "chapter_range": ch_range,
                "start_chapter": actual_ch_nums[0] if actual_ch_nums else None,
                "end_chapter": actual_ch_nums[-1] if actual_ch_nums else None,
                "chapters_count": len(actual_ch_nums) if actual_ch_nums else len(chunk),
                "chapters": actual_ch_nums,
                "archive_format": "zip_stored",
                "entries": entries_meta,
                "direct_url": f"https://huggingface.co/datasets/{repo_id}/resolve/main/{remote_path}",
                "download_url": dl_url,
                "uploaded_at": _utc_iso(),
            }
            zip_records.append(zip_record)

            if upload_telegram:
                try:
                    from telegram_uploader import send_zip_bundle_to_telegram
                    first_cov = next((b.get("cover_path") for b in chunk if b.get("cover_path") and os.path.exists(b["cover_path"])), None)
                    send_zip_bundle_to_telegram(
                        zip_path=zip_local,
                        series_title=eff_series,
                        chapter_range=ch_range,
                        chapters_count=len(actual_ch_nums) or len(chunk),
                        thumb_path=first_cov,
                        hf_dl_url=dl_url,
                    )
                except Exception as tge:
                    print(f"[!] Warning delivering ZIP '{zip_filename}' to Telegram: {tge}", flush=True)

            if os.path.exists(zip_local):
                try:
                    os.remove(zip_local)
                except Exception:
                    pass
    finally:
        if created_dir and os.path.exists(zip_dir):
            shutil.rmtree(zip_dir, ignore_errors=True)

    if zip_records and not defer_index:
        _update_remote_indexes(api, repo_id, repo_type, token, folder, zip_records)

    return zip_records


def upload_bundles_batch_to_hf(
    bundles: list[dict],
    repo_id: str = None,
    token: str = None,
    path_in_repo: str = None,
    repo_type: str = "dataset",
    series_title: str = "",
    defer_index: bool = False,
    max_files_per_commit: int = 120,
    chapters_per_zip: int = 0,
    upload_telegram: bool = False,
) -> list[dict]:
    """
    Uploads multiple chapter bundles into batched atomic HF commits, or packs them into
    uncompressed ZIP_STORED multi-chapter archives when `chapters_per_zip > 0`.
    """
    if chapters_per_zip and int(chapters_per_zip) > 0:
        return upload_zip_bundles_to_hf(
            bundles=bundles,
            chapters_per_zip=int(chapters_per_zip),
            repo_id=repo_id,
            token=token,
            path_in_repo=path_in_repo,
            repo_type=repo_type,
            series_title=series_title,
            defer_index=defer_index,
            upload_telegram=upload_telegram,
        )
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
    upload_telegram: bool = False,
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

    if package_as_zip and not extra_files:
        single_bundle = {
            "audio_path": audio_path or video_path,
            "cover_path": cover_path,
            "subtitles_path": subtitles_path,
            "timeline_path": timeline_path,
            "srt_path": srt_path,
            "lrc_path": lrc_path,
            "chapter_range": chapter_range,
            "series_title": series_title,
            "extra_meta": extra_meta,
        }
        z_recs = upload_zip_bundles_to_hf(
            bundles=[single_bundle],
            chapters_per_zip=1,
            repo_id=repo_id,
            token=token,
            path_in_repo=path_in_repo,
            repo_type=repo_type,
            series_title=series_title,
            defer_index=defer_index,
            upload_telegram=upload_telegram,
        )
        z0 = z_recs[0] if z_recs else {}
        return {"chapter_zip": z0, "all": z_recs}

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
        if not defer_index:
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

    series_meta_fields = {}
    try:
        from novel_info_manager import get_novel_info
        ninfo = get_novel_info(series_title) or {}
        if isinstance(ninfo, dict):
            author_val = str(ninfo.get("author") or "").strip()
            if author_val and author_val.lower() not in ("author", "unknown", "unknown writer", "audiobook release"):
                series_meta_fields["author"] = author_val
            genre_val = str(ninfo.get("genre") or "").strip()
            if genre_val and genre_val.lower() not in ("genre", "unknown"):
                series_meta_fields["genre"] = genre_val
            status_val = str(ninfo.get("status") or "").strip()
            if status_val and status_val.lower() not in ("status", "unknown"):
                series_meta_fields["status"] = status_val
            desc_val = str(ninfo.get("description") or "").strip()
            if desc_val and len(desc_val) >= 12:
                series_meta_fields["description"] = desc_val
    except Exception:
        pass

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
        if series_meta_fields:
            rec.update(series_meta_fields)
        uploaded[role] = rec
        new_records.append(rec)
        print(f"[✓] [HF] [{role.upper()}] '{target_name}' -> {remote_path} ({file_mb:.2f} MB)", flush=True)

    if new_records:
        _update_remote_indexes(api, repo_id, repo_type, token, folder, new_records)

    return uploaded


def _parse_chapters_filter(chapters_spec) -> set[int] | None:
    """Parses a comma/range chapter specification (e.g. '8887,8888,9999' or '1-200') safely."""
    if chapters_spec is None:
        return None
    if isinstance(chapters_spec, (set, list, tuple)):
        parsed = {int(x) for x in chapters_spec if str(x).strip().isdigit()}
        if not parsed:
            raise ValueError(f"Chapters filter resolved to an empty set: {chapters_spec!r}")
        return parsed
    raw = str(chapters_spec).strip()
    if not raw:
        return None
    parsed = set()
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = [part.strip() for part in tok.split("-", 1)]
            if a_s.isdigit() and b_s.isdigit():
                lo, hi = int(a_s), int(b_s)
                parsed.update(range(min(lo, hi), max(lo, hi) + 1))
        elif tok.isdigit():
            parsed.add(int(tok))
    if not parsed:
        raise ValueError(f"Invalid chapters filter (no chapter numbers found): {chapters_spec!r}")
    return parsed


def _record_chapters_set(rec: dict) -> set[int]:
    chs = {int(c) for c in (rec.get("chapters") or []) if str(c).isdigit()}
    for em in (rec.get("entries") or []):
        if not isinstance(em, dict):
            continue
        em_s, em_e = em.get("start_chapter"), em.get("end_chapter")
        if em_s is not None and em_e is not None and str(em_s).isdigit() and str(em_e).isdigit():
            lo, hi = int(em_s), int(em_e)
            chs.update(range(min(lo, hi), max(lo, hi) + 1))
        elif em.get("chapter") is not None and str(em["chapter"]).isdigit():
            chs.add(int(em["chapter"]))
    if chs:
        return chs
    inferred = _infer_record_chapter(rec)
    return {inferred} if inferred is not None else set()


def purge_novel_chapters_on_hf(
    novel_name: str,
    repo_id: str = None,
    token: str = None,
    repo_type: str = "dataset",
    keep_series_assets: bool = True,
    max_deletes_per_commit: int = 250,
    chapters_filter=None,
    dry_run: bool = False,
) -> dict:
    """
    Removes uploaded chapter blobs and chapter records inside `<novel_name>/` on HF.
    When `chapters_filter` is omitted, purges all chapter blobs while optionally keeping
    `series_cover` and `series_poster`. When `chapters_filter` is given (e.g. `'8887,8888,9999'`),
    only records whose chapters belong exclusively to that set (and their exclusive blobs) are deleted.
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

    target_chs = _parse_chapters_filter(chapters_filter)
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
    dropped_records = []
    dropped_paths = set()

    if target_chs is not None:
        for rec in existing_records:
            if not isinstance(rec, dict):
                continue
            if keep_series_assets and rec.get("role") in ("series_cover", "series_poster"):
                kept_records.append(rec)
                if rec.get("path"):
                    kept_paths.add(rec["path"])
                continue
            rec_chs = _record_chapters_set(rec)
            if rec_chs and rec_chs.issubset(target_chs):
                dropped_records.append(rec)
                if rec.get("path"):
                    dropped_paths.add(rec["path"])
            else:
                kept_records.append(rec)
                if rec.get("path"):
                    kept_paths.add(rec["path"])
    else:
        if keep_series_assets:
            for rec in existing_records:
                if isinstance(rec, dict) and rec.get("role") in ("series_cover", "series_poster"):
                    kept_records.append(rec)
                    if rec.get("path"):
                        kept_paths.add(rec["path"])

    all_files = _hf_call_with_backoff(api.list_repo_files, repo_id=repo_id, repo_type=repo_type, label="HF list_repo_files")
    if target_chs is not None:
        repo_file_set = set(all_files)
        delete_paths = sorted(p for p in dropped_paths if p in repo_file_set and p not in kept_paths)
        if not dropped_records and not delete_paths:
            print(f"[i] [HF] No matching records or blobs found for chapters {sorted(target_chs)} in '{folder}/'.", flush=True)
            return {
                "novel": folder,
                "kept_records": len(kept_records),
                "matched_records": 0,
                "deleted_files": 0,
                "commits": 0,
            }
    else:
        delete_paths = sorted(p for p in all_files if p.startswith(f"{folder}/") and p not in kept_paths)

    if dry_run:
        return {
            "novel": folder,
            "dry_run": True,
            "kept_records": len(kept_records),
            "matched_records": len(dropped_records) if target_chs is not None else len(delete_paths),
            "deleted_files": len(delete_paths),
            "commits": 0,
        }

    tmp_db_path = f"tmp_purge_db_{os.getpid()}_{int(time.time())}.json"
    commit_msg = (
        f"Purge {len(dropped_records)} chapter record(s) from {folder}/db.json (chapters {sorted(target_chs)})"
        if target_chs is not None
        else f"Clear chapter records in {folder}/db.json (kept {len(kept_records)} series asset(s))"
    )
    try:
        with open(tmp_db_path, "w", encoding="utf-8") as f:
            json.dump(kept_records, f, indent=2, ensure_ascii=False)
        if CommitOperationAdd is not None and callable(getattr(api, "create_commit", None)):
            _hf_commit_operations(
                api,
                repo_id,
                repo_type,
                [CommitOperationAdd(path_in_repo=db_filename, path_or_fileobj=tmp_db_path)],
                commit_msg,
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

    print(f"[✓] [HF] Purged {len(delete_paths)} chapter file(s) from '{folder}/' in {commits} commit(s); kept {len(kept_records)} record(s).", flush=True)
    res = {"novel": folder, "kept_records": len(kept_records), "deleted_files": len(delete_paths), "commits": commits}
    if target_chs is not None:
        res["matched_records"] = len(dropped_records)
    return res


def _normalize_asset_stem(name: str) -> str:
    base = re.sub(
        r"(_subtitles\.(?:srt|lrc|json)|_(?:cover|thumb)\.(?:jpg|jpeg|png|webp)|_timeline\.(?:json|txt)|_chapters\.json|\.info\.json|\.(?:opus|mp3|m4a|m4b|ogg|srt|lrc|json|jpg|jpeg|png|webp))$",
        "",
        name or "",
        flags=re.I,
    )
    return base.strip().lower()


def _infer_record_chapter(rec: dict) -> int | None:
    chs = rec.get("chapters")
    if isinstance(chs, list) and len(chs) == 1:
        return int(chs[0])
    m = re.search(r"Chapter\s*0*(\d+)", str(rec.get("original_name") or ""), re.I)
    return int(m.group(1)) if m else None


def _collect_longform_covered_chapters(records: list[dict]) -> set[int]:
    """Returns all chapter numbers already covered by chapter_zip or multi-chapter compilations."""
    covered = set()
    for r in records:
        if not isinstance(r, dict):
            continue
        role = str(r.get("role") or "").lower()
        orig = str(r.get("original_name") or "")
        chs = r.get("chapters") if isinstance(r.get("chapters"), list) else []
        if role == "chapter_zip":
            covered.update(int(c) for c in chs if str(c).isdigit())
            for e in r.get("entries") or []:
                if isinstance(e, dict) and e.get("chapter") is not None:
                    covered.add(int(e["chapter"]))
            continue
        if role in ("chapter_audio", "audio") or orig.lower().endswith((".opus", ".mp3", ".m4a", ".m4b")):
            m_rng = re.search(r"Chapters?\s*0*(\d+)\s*[-–—]\s*0*(\d+)", orig, re.I)
            if len(chs) > 1:
                covered.update(int(c) for c in chs if str(c).isdigit())
            if m_rng:
                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                covered.update(range(min(a, b), max(a, b) + 1))
    return covered


def prune_redundant_single_chapters_on_hf(
    novel_name: str,
    repo_id: str = None,
    token: str = None,
    repo_type: str = "dataset",
    uploaded_date: str = None,
    dry_run: bool = False,
    max_deletes_per_commit: int = 250,
) -> dict:
    """
    Deletes standalone single-chapter HF records (and their `.opus` / `_cover` / `_srt` / `_lrc` /
    `_subtitles.json` / `_timeline.json` blobs) whose chapters are already covered by multi-chapter
    long-form releases or `chapter_zip` archives, while preserving non-overlapping daily singles
    and series covers.
    """
    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    folder = (novel_name or "").strip().strip("/")
    if not folder:
        raise ValueError("novel_name must be a non-empty folder name.")
    if not token:
        raise ValueError("HF_TOKEN is required.")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    api = HfApi(token=token)
    db_filename = f"{folder}/db.json"
    db_local = _hf_call_with_backoff(
        hf_hub_download, repo_id=repo_id, filename=db_filename, repo_type=repo_type, token=token, force_download=True, label="HF dl db.json"
    )
    with open(db_local, "r", encoding="utf-8") as f:
        existing_records = json.load(f)
    if not isinstance(existing_records, list):
        existing_records = []

    longform_chs = _collect_longform_covered_chapters(existing_records)
    date_prefix = (uploaded_date or "").strip()

    drop_stems = set()
    drop_record_ids = set()
    dropped_audio_chs = set()
    for idx, r in enumerate(existing_records):
        if not isinstance(r, dict):
            continue
        role = str(r.get("role") or "").lower()
        if role in ("series_cover", "series_poster", "chapter_zip"):
            continue
        orig = str(r.get("original_name") or "")
        is_audio = role in ("chapter_audio", "audio") or orig.lower().endswith((".opus", ".mp3", ".m4a", ".m4b"))
        if not is_audio:
            continue
        chs = r.get("chapters") if isinstance(r.get("chapters"), list) else []
        if len(chs) > 1 or re.search(r"Chapters?\s*0*(\d+)\s*[-–—]\s*0*(\d+)", orig, re.I):
            continue
        ch_num = _infer_record_chapter(r)
        if ch_num is None or ch_num not in longform_chs:
            continue
        if date_prefix and not str(r.get("uploaded_at") or "").startswith(date_prefix):
            continue
        drop_record_ids.add(idx)
        dropped_audio_chs.add(ch_num)
        st = _normalize_asset_stem(orig)
        if st:
            drop_stems.add(st)

    for idx, r in enumerate(existing_records):
        if idx in drop_record_ids or not isinstance(r, dict):
            continue
        role = str(r.get("role") or "").lower()
        if role in ("series_cover", "series_poster", "chapter_zip"):
            continue
        orig = str(r.get("original_name") or "")
        st = _normalize_asset_stem(orig)
        if not st or st not in drop_stems:
            continue
        if date_prefix and r.get("uploaded_at") and not str(r.get("uploaded_at")).startswith(date_prefix):
            continue
        drop_record_ids.add(idx)

    kept_records = [r for idx, r in enumerate(existing_records) if idx not in drop_record_ids]
    still_referenced = {r.get("path") for r in kept_records if isinstance(r, dict) and r.get("path")}
    delete_paths = sorted(
        {
            r.get("path")
            for idx, r in enumerate(existing_records)
            if idx in drop_record_ids and isinstance(r, dict) and r.get("path") and r["path"] not in still_referenced
        }
    )

    result = {
        "novel": folder,
        "dropped_chapters": sorted(dropped_audio_chs),
        "removed_records": len(drop_record_ids),
        "kept_records": len(kept_records),
        "deleted_files": len(delete_paths),
        "dry_run": bool(dry_run),
    }
    if dry_run or not drop_record_ids:
        return result

    tmp_dir = tempfile.mkdtemp(prefix="prune_hf_")
    try:
        db_tmp = os.path.join(tmp_dir, "db.json")
        html_tmp = os.path.join(tmp_dir, "index.html")
        manifest_tmp = os.path.join(tmp_dir, "manifest.json")
        with open(db_tmp, "w", encoding="utf-8") as f:
            json.dump(kept_records, f, indent=2, ensure_ascii=False)
        with open(html_tmp, "w", encoding="utf-8") as f:
            f.write(HTML_FRONTEND_TEMPLATE)

        try:
            m_local = _hf_call_with_backoff(
                hf_hub_download, repo_id=repo_id, filename="manifest.json", repo_type=repo_type, token=token, force_download=True, label="HF dl manifest"
            )
            with open(m_local, "r", encoding="utf-8") as mf:
                m_data = json.load(mf)
            novels_list = m_data.get("novels", []) if isinstance(m_data, dict) else []
        except Exception:
            novels_list = []
        if folder not in novels_list:
            novels_list.append(folder)
        with open(manifest_tmp, "w", encoding="utf-8") as mf:
            json.dump({"novels": novels_list, "updated_at": _utc_iso()}, mf, indent=2)

        idx_ops = [
            CommitOperationAdd(path_in_repo=db_filename, path_or_fileobj=db_tmp),
            CommitOperationAdd(path_in_repo=f"{folder}/index.html", path_or_fileobj=html_tmp),
            CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=manifest_tmp),
        ]
        _hf_commit_operations(
            api, repo_id, repo_type, idx_ops,
            f"Prune {len(dropped_audio_chs)} redundant single chapter(s) from {folder}",
        )

        chunk_sz = max(1, int(max_deletes_per_commit))
        if delete_paths:
            if CommitOperationDelete is not None and callable(getattr(api, "create_commit", None)):
                for i in range(0, len(delete_paths), chunk_sz):
                    sub = delete_paths[i : i + chunk_sz]
                    ops = [CommitOperationDelete(path_in_repo=p) for p in sub]
                    _hf_commit_operations(api, repo_id, repo_type, ops, f"Delete {len(sub)} redundant single-chapter blob(s) in {folder}")
            else:
                for p in delete_paths:
                    _hf_call_with_backoff(api.delete_file, path_in_repo=p, repo_id=repo_id, repo_type=repo_type, label=f"HF del {os.path.basename(p)}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return result


def repackage_novel_chapters_on_hf(
    novel_name: str,
    chapters_per_zip: int = 50,
    repo_id: str = None,
    token: str = None,
    repo_type: str = "dataset",
    upload_telegram: bool = False,
    chapters_filter: str = None,
    work_dir: str = None,
) -> dict:
    """
    Repackages existing individually uploaded HF chapter files into uncompressed `ZIP_STORED`
    multi-chapter archives (`chapters_per_zip` per ZIP), optionally uploads each ZIP bundle to
    Telegram, updates `<Novel>/db.json` atomically, and deletes the superseded loose `.dat` files.
    """
    import concurrent.futures

    token = token or os.getenv("HF_TOKEN")
    repo_id = repo_id or os.getenv("HF_REPO", "ausable14/DB")
    folder = (novel_name or "").strip().strip("/")
    if not folder:
        raise ValueError("novel_name must be a non-empty folder name.")
    if not token:
        raise ValueError("HF_TOKEN is required.")
    if HfApi is None:
        raise ImportError("huggingface_hub package is not installed.")

    allowed_chs = _parse_chapters_filter(chapters_filter)

    api = HfApi(token=token)
    db_filename = f"{folder}/db.json"
    db_local = _hf_call_with_backoff(
        hf_hub_download, repo_id=repo_id, filename=db_filename, repo_type=repo_type, token=token, force_download=True, label="HF dl db.json"
    )
    with open(db_local, "r", encoding="utf-8") as f:
        existing_records = json.load(f)
    if not isinstance(existing_records, list):
        existing_records = []

    _stem_of = _normalize_asset_stem
    _ch_of = _infer_record_chapter

    by_stem = {}
    by_ch = {}
    series_keep_paths = set()
    for r in existing_records:
        if not isinstance(r, dict):
            continue
        role = r.get("role", "")
        if role in ("series_cover", "series_poster", "chapter_zip"):
            if r.get("path"):
                series_keep_paths.add(r["path"])
            continue
        orig = str(r.get("original_name") or "")
        st = _stem_of(orig)
        if st:
            by_stem.setdefault(st, []).append(r)
        ch = _ch_of(r)
        if ch is not None:
            by_ch.setdefault(ch, []).append(r)

    # Collect chapters that currently have individual audio records
    ch_items = []
    for r in existing_records:
        if not isinstance(r, dict):
            continue
        orig = str(r.get("original_name") or "").lower()
        role = r.get("role", "")
        if role == "chapter_zip" or not (role in ("chapter_audio", "audio") or orig.endswith((".opus", ".mp3", ".m4a", ".m4b"))):
            continue
        ch = _ch_of(r)
        if ch is None:
            continue
        if allowed_chs is not None and ch not in allowed_chs:
            continue
        stem = _stem_of(r.get("original_name", ""))
        group_recs = list(by_stem.get(stem) or [])
        if r not in group_recs:
            group_recs.append(r)
        # Fallback match any same-chapter companion missing from stem group
        present_roles = {x.get("role") for x in group_recs}
        for cand in by_ch.get(ch, []):
            if cand not in group_recs and cand.get("role") not in present_roles:
                group_recs.append(cand)
        ch_items.append((ch, r, group_recs))

    ch_items.sort(key=lambda x: x[0])
    # Deduplicate same chapter keeping first/newest matching DB order
    seen_chs = set()
    unique_items = []
    for ch, aud_r, grp in ch_items:
        if ch not in seen_chs:
            seen_chs.add(ch)
            unique_items.append((ch, aud_r, grp))

    if not unique_items:
        return {"novel": folder, "zips_created": 0, "chapters_repackaged": 0, "deleted_files": 0}

    chunk_sz = max(1, int(chapters_per_zip or 50))
    root_tmp = work_dir or tempfile.mkdtemp(prefix="repack_hf_")
    os.makedirs(root_tmp, exist_ok=True)
    cleanup_root = work_dir is None
    total_zips = 0
    total_chapters = 0
    total_deleted = 0

    try:
        for i in range(0, len(unique_items), chunk_sz):
            chunk = unique_items[i : i + chunk_sz]
            chunk_dir = os.path.join(root_tmp, f"chunk_{i // chunk_sz + 1}")
            os.makedirs(chunk_dir, exist_ok=True)
            dl_tasks = {}
            for ch, aud_r, grp in chunk:
                for gr in grp:
                    rp = gr.get("path")
                    on = gr.get("original_name")
                    if rp and on and rp not in dl_tasks:
                        dl_tasks[rp] = os.path.join(chunk_dir, on)

            def _dl_one(item):
                rp, dest = item
                lp = _hf_call_with_backoff(
                    hf_hub_download, repo_id=repo_id, filename=rp, repo_type=repo_type, token=token, label=f"HF dl {os.path.basename(dest)}"
                )
                shutil.copy2(lp, dest)

            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(_dl_one, dl_tasks.items()))

            bundles = []
            remove_paths = set()
            for ch, aud_r, grp in chunk:
                b = {"chapter_range": str(ch), "series_title": folder, "extra_meta": {}}
                for k in ("duration_sec", "source_part", "stitched"):
                    if aud_r.get(k) is not None:
                        b["extra_meta"][k] = aud_r[k]
                for gr in grp:
                    rp = gr.get("path")
                    on = gr.get("original_name") or ""
                    local_f = os.path.join(chunk_dir, on)
                    if rp and rp not in series_keep_paths:
                        remove_paths.add(rp)
                    if not os.path.exists(local_f):
                        continue
                    role = gr.get("role", "")
                    ol = on.lower()
                    if role in ("chapter_audio", "audio") or ol.endswith((".opus", ".mp3", ".m4a", ".m4b")):
                        b["audio_path"] = local_f
                    elif role == "cover" or ol.endswith(("_cover.webp", "_cover.jpg", "_cover.png")):
                        b["cover_path"] = local_f
                    elif role == "subtitles" or ol.endswith("_subtitles.json"):
                        b["subtitles_path"] = local_f
                    elif role == "timeline" or ol.endswith("_timeline.json"):
                        b["timeline_path"] = local_f
                    elif role == "srt" or ol.endswith(".srt"):
                        b["srt_path"] = local_f
                    elif role == "lrc" or ol.endswith(".lrc"):
                        b["lrc_path"] = local_f
                if b.get("audio_path"):
                    bundles.append(b)

            new_zips = upload_zip_bundles_to_hf(
                bundles=bundles,
                chapters_per_zip=len(bundles),
                repo_id=repo_id,
                token=token,
                path_in_repo=folder,
                repo_type=repo_type,
                series_title=folder,
                defer_index=True,
                upload_telegram=upload_telegram,
                work_dir=chunk_dir,
            )
            if new_zips:
                _update_remote_indexes(api, repo_id, repo_type, token, folder, new_zips, remove_paths=remove_paths)
                for z in new_zips:
                    if z.get("path"):
                        series_keep_paths.add(z["path"])
                del_list = sorted(p for p in remove_paths if p not in series_keep_paths)
                del_chunk_sz = 250
                if del_list:
                    if CommitOperationDelete is not None and callable(getattr(api, "create_commit", None)):
                        for d_i in range(0, len(del_list), del_chunk_sz):
                            sub_del = del_list[d_i : d_i + del_chunk_sz]
                            ops = [CommitOperationDelete(path_in_repo=p) for p in sub_del]
                            _hf_commit_operations(api, repo_id, repo_type, ops, f"Remove {len(sub_del)} repackaged individual files from {folder}")
                    else:
                        for p in del_list:
                            _hf_call_with_backoff(api.delete_file, path_in_repo=p, repo_id=repo_id, repo_type=repo_type, label=f"HF del {os.path.basename(p)}")
                    total_deleted += len(del_list)
                total_zips += len(new_zips)
                total_chapters += len(bundles)

            shutil.rmtree(chunk_dir, ignore_errors=True)
    finally:
        if cleanup_root and os.path.exists(root_tmp):
            shutil.rmtree(root_tmp, ignore_errors=True)

    return {
        "novel": folder,
        "zips_created": total_zips,
        "chapters_repackaged": total_chapters,
        "deleted_files": total_deleted,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Upload, repackage, or purge files in Hugging Face dataset repo.")
    parser.add_argument("file", nargs="?", help="File to upload")
    parser.add_argument("--repo", default=os.getenv("HF_REPO", "ausable14/DB"), help="HF Repo ID")
    parser.add_argument("--folder", default=os.getenv("HF_FOLDER", ""), help="Folder path inside repo")
    parser.add_argument("--purge-chapters", metavar="NOVEL", help="Delete uploaded chapter blobs and records inside NOVEL/ on HF (all chapters unless --chapters filter is given)")
    parser.add_argument("--repackage-zips", metavar="NOVEL", help="Repackage individual HF chapter files into bundled ZIP_STORED archives")
    parser.add_argument("--prune-single-duplicates", metavar="NOVEL", help="Delete standalone single-chapter files already covered by long-form multi-chapter releases")
    parser.add_argument("--uploaded-on", help="Optional UTC YYYY-MM-DD prefix filter for --prune-single-duplicates (e.g. 2026-12-04)")
    parser.add_argument("--dry-run", action="store_true", help="Inspect matches without modifying Hugging Face")
    parser.add_argument("--chapters-per-zip", type=int, default=50, help="Chapters per bundled ZIP archive (default: 50)")
    parser.add_argument("--chapters", help="Optional chapter filter for --repackage-zips or --purge-chapters (e.g. 1-200 or 8887,8888,9999)")
    parser.add_argument("--upload-telegram", action="store_true", help="Also upload created ZIP bundle(s) to Telegram")
    args = parser.parse_args()

    if args.purge_chapters:
        res = purge_novel_chapters_on_hf(
            args.purge_chapters,
            repo_id=args.repo,
            chapters_filter=args.chapters,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.prune_single_duplicates:
        res = prune_redundant_single_chapters_on_hf(
            args.prune_single_duplicates,
            repo_id=args.repo,
            uploaded_date=args.uploaded_on,
            dry_run=args.dry_run,
        )
        print(json.dumps(res, indent=2))
    elif args.repackage_zips:
        res = repackage_novel_chapters_on_hf(
            args.repackage_zips,
            chapters_per_zip=args.chapters_per_zip,
            repo_id=args.repo,
            upload_telegram=args.upload_telegram,
            chapters_filter=args.chapters,
        )
        print(json.dumps(res, indent=2))
    elif args.file:
        record = upload_to_hf(args.file, repo_id=args.repo, path_in_repo=args.folder)
        print(json.dumps(record, indent=2))
    else:
        parser.error("Provide a file to upload, --repackage-zips NOVEL, or --purge-chapters NOVEL")
