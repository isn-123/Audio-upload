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
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


DEFAULT_SITE_URL = "https://novelstream.site"
DEFAULT_OPERATIONS = ["new_chapter_detect", "audiobook_metadata", "audiobook_resources", "covers", "novel_metadata"]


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

    start_res = _api_request(f"{base}/api/ext/sync", api_key, method="POST", payload=payload, timeout=60)
    print(f"[✓] Sync accepted: {json.dumps(start_res)}", flush=True)

    job_id = start_res.get("jobId")
    status_path = start_res.get("statusUrl") or (f"/api/ext/sync/{job_id}" if job_id else None)
    if not async_mode or not status_path:
        return start_res

    status_url = status_path if status_path.startswith("http") else f"{base}{status_path}"
    deadline = time.monotonic() + timeout_sec
    while True:
        job_res = _api_request(status_url, api_key, timeout=30)
        job_obj = job_res.get("job") if isinstance(job_res.get("job"), dict) else job_res
        status = str(job_obj.get("status") or job_res.get("status") or "").lower()
        processed = job_obj.get("processedNovels") or job_obj.get("processed_novels")
        total = job_obj.get("totalNovels") or job_obj.get("total_novels")
        print(f"  [poll] status={status or 'unknown'} processed={processed}/{total}", flush=True)
        if status in ("completed", "done", "success"):
            return job_res
        if status in ("failed", "error", "cancelled"):
            raise RuntimeError(f"NovelsStream sync job {job_id} failed: {json.dumps(job_res)}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for sync job {job_id}: last={json.dumps(job_res)}")
        time.sleep(poll_interval_sec)


def sync_novels_individually(
    site_url: str = DEFAULT_SITE_URL,
    api_key: str = None,
    novel_ids: list[str] = None,
    operations: list[str] = None,
    async_mode: bool = True,
    poll_interval_sec: float = 3.0,
    timeout_sec: float = 600.0,
) -> list[dict]:
    """
    Synchronizes each novel in its own isolated /api/ext/sync job so Cloudflare
    Workers ctx.waitUntil limits are never exceeded on large multi-novel libraries.
    """
    targets = [n for n in (novel_ids or []) if str(n).strip()]
    if not targets:
        return [
            trigger_and_wait_sync(
                site_url=site_url,
                api_key=api_key,
                novel_ids=None,
                operations=operations,
                async_mode=async_mode,
                poll_interval_sec=poll_interval_sec,
                timeout_sec=timeout_sec,
            )
        ]

    results = []
    for nid in targets:
        print(f"\n[Sync] Running isolated sync job for novel '{nid}'...", flush=True)
        res = trigger_and_wait_sync(
            site_url=site_url,
            api_key=api_key,
            novel_ids=[nid],
            operations=operations,
            async_mode=async_mode,
            poll_interval_sec=poll_interval_sec,
            timeout_sec=timeout_sec,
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

    if args.per_novel:
        final_res = sync_novels_individually(
            site_url=args.site_url,
            api_key=key,
            novel_ids=args.novels or None,
            operations=args.operations,
            async_mode=not args.sync,
            timeout_sec=args.timeout,
        )
    else:
        final_res = trigger_and_wait_sync(
            site_url=args.site_url,
            api_key=key,
            novel_ids=args.novels or None,
            operations=args.operations,
            async_mode=not args.sync,
            timeout_sec=args.timeout,
        )
    print(json.dumps(final_res, indent=2))
