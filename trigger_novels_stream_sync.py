#!/usr/bin/env python3
"""
trigger_novels_stream_sync.py
Triggers NovelsStream external synchronization API (/api/ext/sync), polls the
job status endpoint (/api/ext/sync/:jobId) until completion, and verifies synced
novels & covers on the website. Uses NOVELS_STREAM_API_KEY env var only.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_SITE_URL = "https://novelstream.site"
DEFAULT_OPERATIONS = ["new_chapter_detect", "audiobook_metadata", "audiobook_resources", "chapter_content", "covers", "novel_metadata"]


def slugify_novel_title(title: str) -> str:
    """Matches NovelsStream slugify() for mapping HF folder/series titles to novel IDs."""
    cleaned = re.sub(r"['’]", "", (title or "").lower())
    return re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")[:90]


def resolve_sync_novel_slugs(series_titles: list[str] = None, hf_folder: str = None) -> list[str]:
    """Resolves unique NovelsStream novel slugs from uploaded series titles / HF folder."""
    generic = {"", "novel", "novel-audiobook", "audiobook"}
    seen = set()
    slugs = []
    candidates = list(series_titles or [])
    env_folder = (hf_folder if hf_folder is not None else os.getenv("HF_FOLDER") or "").strip()
    if env_folder:
        candidates.append(env_folder)
    for raw in candidates:
        slug = slugify_novel_title(str(raw or "").strip())
        if slug and slug not in generic and slug not in seen:
            seen.add(slug)
            slugs.append(slug)
    return slugs


def run_post_upload_sync(
    series_titles: list[str] = None,
    upload_target: str = "hf",
    no_sync: bool = False,
    operations: list[str] = None,
    stall_timeout_sec: float = 120.0,
) -> bool:
    """Triggers trigger_novels_stream_sync.py after HF uploads when NOVELS_STREAM_API_KEY is configured."""
    if no_sync:
        print("[i] Skipping NovelsStream sync (--no-sync).", flush=True)
        return False
    if (upload_target or "").lower().strip() not in ("hf", "huggingface"):
        return False
    if not (os.getenv("NOVELS_STREAM_API_KEY") or "").strip():
        print("[i] Skipping NovelsStream sync (NOVELS_STREAM_API_KEY not set).", flush=True)
        return False

    slugs = resolve_sync_novel_slugs(series_titles)
    sync_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trigger_novels_stream_sync.py")
    ops = list(operations or DEFAULT_OPERATIONS)
    cmd = [sys.executable, "-u", sync_script]
    if slugs:
        cmd.extend(["--novels", *slugs])
    cmd.extend([
        "--operations",
        *ops,
        "--per-novel",
        "--split-operations",
        "--stall-timeout",
        str(int(stall_timeout_sec) if float(stall_timeout_sec).is_integer() else stall_timeout_sec),
        "--sync-fallback",
    ])
    print(f"[▶] Triggering NovelsStream sync: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"NovelsStream sync failed with exit code {res.returncode}")
    return True


def _api_request(url: str, api_key: str, method: str = "GET", payload: dict = None, timeout: int = 30) -> dict:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "NovelsStreamSyncClient/1.0",
        "Accept": "application/json",
    }
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    cur_url = url
    for _ in range(5):
        req = urllib.request.Request(cur_url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (307, 308):
                loc = e.headers.get("Location") if e.headers else None
                if loc:
                    next_url = urllib.parse.urljoin(cur_url, loc)
                    if next_url.startswith("https://"):
                        cur_url = next_url
                        continue
            raise
    raise RuntimeError(f"Too many redirects calling {url}")


def list_registered_novels(site_url: str, api_key: str) -> list[dict]:
    data = _api_request(f"{site_url.rstrip('/')}/api/ext/novels", api_key)
    return data.get("novels", [])


def trigger_and_wait_sync(
    site_url: str = DEFAULT_SITE_URL,
    api_key: str = None,
    novel_ids: list[str] = None,
    operations: list[str] = None,
    async_mode: bool = True,
    poll_interval_sec: float = 3.0,
    timeout_sec: float = 600.0,
    stall_timeout_sec: float = None,
    sync_fallback: bool = False,
) -> dict:
    api_key = (api_key or os.getenv("NOVELS_STREAM_API_KEY") or "").strip()
    if not api_key:
        raise ValueError("NOVELS_STREAM_API_KEY environment variable is required.")

    base = site_url.rstrip("/")
    ops = operations or list(DEFAULT_OPERATIONS)

    # Resolve/confirm novel IDs from API if needed
    existing = list_registered_novels(base, api_key)
    print(f"[i] NovelsStream currently lists {len(existing)} novel(s): {[n.get('id') for n in existing]}", flush=True)

    payload = {
        "operations": ops,
        "async": async_mode,
    }
    if novel_ids:
        payload["novelIds"] = novel_ids

    # Wait briefly if a previous sync job lock (HTTP 409) is still winding down
    start_res = None
    for attempt in range(4):
        try:
            start_res = _api_request(f"{base}/api/ext/sync", api_key, method="POST", payload=payload, timeout=60)
            break
        except urllib.error.HTTPError as e:
            if e.code == 409 and attempt < 3:
                print(f"[!] Sync returned 409 Conflict (active job lock); retrying in 20s ({attempt + 1}/3)...", flush=True)
                time.sleep(20)
                continue
            raise
    print(f"[✓] Sync accepted: {json.dumps(start_res)}", flush=True)

    job_id = start_res.get("jobId")
    status_path = start_res.get("statusUrl") or (f"/api/ext/sync/{job_id}" if job_id else None)
    if not async_mode or not status_path:
        return start_res

    status_url = status_path if status_path.startswith("http") else f"{base}{status_path}"
    now = time.monotonic()
    deadline = now + timeout_sec
    last_progress_at = now
    last_sig = None
    while True:
        job_res = _api_request(status_url, api_key, timeout=30)
        job_obj = job_res.get("job") if isinstance(job_res.get("job"), dict) else job_res
        status = str(job_obj.get("status") or job_res.get("status") or "").lower()
        processed = job_obj.get("processedNovels") or job_obj.get("processed_novels")
        total = job_obj.get("totalNovels") or job_obj.get("total_novels")
        sig = (status, processed, total)
        if sig != last_sig:
            last_sig = sig
            last_progress_at = time.monotonic()
        print(f"  [poll] status={status or 'unknown'} processed={processed}/{total}", flush=True)
        if status in ("completed", "done", "success"):
            return job_res
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"NovelsStream sync job {job_id} failed: {json.dumps(job_res)}")
        cur_t = time.monotonic()
        stalled = (
            stall_timeout_sec is not None
            and stall_timeout_sec > 0
            and (cur_t - last_progress_at) >= stall_timeout_sec
            and processed in (None, 0)
        )
        if cur_t >= deadline or stalled:
            if sync_fallback and async_mode:
                print(f"[!] Sync job {job_id} {'stalled' if stalled else 'timed out'}; retrying synchronously (async=false)...", flush=True)
                sync_payload = {"operations": ops, "async": False}
                if novel_ids:
                    sync_payload["novelIds"] = novel_ids
                for fb_try in range(3):
                    try:
                        return _api_request(f"{base}/api/ext/sync", api_key, method="POST", payload=sync_payload, timeout=95)
                    except urllib.error.HTTPError as e:
                        if e.code == 409:
                            late_res = _api_request(status_url, api_key, timeout=30)
                            late_obj = late_res.get("job") if isinstance(late_res.get("job"), dict) else late_res
                            late_st = str(late_obj.get("status") or late_res.get("status") or "").lower()
                            if late_st in ("completed", "done", "success"):
                                return late_res
                            if fb_try < 2:
                                print(f"[!] Sync fallback got 409 Conflict (job {job_id} status={late_st}); retrying in 15s...", flush=True)
                                time.sleep(15)
                                continue
                        raise
            reason = "stalled without progress" if stalled else "Timed out"
            raise TimeoutError(f"{reason} waiting for sync job {job_id}: last={json.dumps(job_res)}")
        time.sleep(poll_interval_sec)


def sync_novels_individually(
    site_url: str = DEFAULT_SITE_URL,
    api_key: str = None,
    novel_ids: list[str] = None,
    operations: list[str] = None,
    async_mode: bool = True,
    poll_interval_sec: float = 3.0,
    timeout_sec: float = 600.0,
    split_operations: bool = False,
    stall_timeout_sec: float = None,
    sync_fallback: bool = False,
) -> list[dict]:
    """
    Synchronizes each novel in its own isolated /api/ext/sync job (and optionally one
    operation per job via `split_operations=True`) so Cloudflare Workers ctx.waitUntil
    and CPU limits are respected on large multi-chapter libraries.
    """
    targets = [n for n in (novel_ids or []) if str(n).strip()]
    op_batches = [[op] for op in (operations or list(DEFAULT_OPERATIONS))] if split_operations else [operations]
    extra_kw = {}
    if stall_timeout_sec is not None:
        extra_kw["stall_timeout_sec"] = stall_timeout_sec
    if sync_fallback:
        extra_kw["sync_fallback"] = True

    if not targets:
        results = []
        for op_batch in op_batches:
            results.append(
                trigger_and_wait_sync(
                    site_url=site_url,
                    api_key=api_key,
                    novel_ids=None,
                    operations=op_batch,
                    async_mode=async_mode,
                    poll_interval_sec=poll_interval_sec,
                    timeout_sec=timeout_sec,
                    **extra_kw,
                )
            )
        return results

    results = []
    for nid in targets:
        for op_batch in op_batches:
            op_label = f" ops={op_batch}" if op_batch else ""
            print(f"\n[Sync] Running isolated sync job for novel '{nid}'{op_label}...", flush=True)
            res = trigger_and_wait_sync(
                site_url=site_url,
                api_key=api_key,
                novel_ids=[nid],
                operations=op_batch,
                async_mode=async_mode,
                poll_interval_sec=poll_interval_sec,
                timeout_sec=timeout_sec,
                **extra_kw,
            )
            results.append(res)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trigger NovelsStream sync and poll until finished.")
    parser.add_argument("--site-url", default=os.getenv("NOVELS_STREAM_URL", DEFAULT_SITE_URL))
    parser.add_argument("--novels", nargs="*", default=["shadow-slave", "lord-of-the-mysteries"])
    parser.add_argument("--operations", nargs="*", default=DEFAULT_OPERATIONS)
    parser.add_argument("--sync", action="store_true", help="Run synchronous sync (async=false).")
    parser.add_argument("--per-novel", action="store_true", help="Dispatch one sync job per novel ID.")
    parser.add_argument("--split-operations", action="store_true", help="Dispatch one isolated job per operation within each novel.")
    parser.add_argument("--stall-timeout", type=float, default=None, help="Fail/fallback early if job stays queued/running with 0 processed for N seconds.")
    parser.add_argument("--sync-fallback", action="store_true", help="If async job stalls or times out, attempt synchronous async=false fallback.")
    parser.add_argument("--list-only", action="store_true")
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args()

    key = (os.getenv("NOVELS_STREAM_API_KEY") or "").strip()
    if not key:
        print("[✗] NOVELS_STREAM_API_KEY environment variable is required.", file=sys.stderr)
        sys.exit(1)

    if args.list_only:
        novels = list_registered_novels(args.site_url, key)
        print(json.dumps(novels, indent=2))
        sys.exit(0)

    if args.per_novel or args.split_operations:
        final_res = sync_novels_individually(
            site_url=args.site_url,
            api_key=key,
            novel_ids=args.novels or None,
            operations=args.operations,
            async_mode=not args.sync,
            timeout_sec=args.timeout,
            split_operations=args.split_operations,
            stall_timeout_sec=args.stall_timeout,
            sync_fallback=args.sync_fallback,
        )
    else:
        final_res = trigger_and_wait_sync(
            site_url=args.site_url,
            api_key=key,
            novel_ids=args.novels or None,
            operations=args.operations,
            async_mode=not args.sync,
            timeout_sec=args.timeout,
            stall_timeout_sec=args.stall_timeout,
            sync_fallback=args.sync_fallback,
        )
    print(json.dumps(final_res, indent=2))
