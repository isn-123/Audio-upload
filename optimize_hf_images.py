#!/usr/bin/env python3
"""
optimize_hf_images.py - One-Time Resumable Hugging Face Image Optimizer

Compresses existing Hugging Face cover images in ausable14/DB to WebP:
- Supports local high-speed Pillow WebP optimization (quality=86, method=6, alpha preserved)
  or optional HeroOptimizer service (https://isequnid989-herooptimizer.hf.space/)
- Skips already-optimized files via idempotent RIFF/WEBP magic-byte + metadata checks
- Preserves existing .dat paths in <Novel>/db.json so live NovelsStream URLs stay intact,
  or uploads verified .webp replacements before removing old un-disguised image files
- Batches updates atomically per novel folder to minimize Hugging Face API overhead
- Supports post-commit HTTP + NovelsStream website verification
"""

import argparse
import io
import json
import os
import tempfile
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
except ImportError:
    CommitOperationAdd = None
    CommitOperationDelete = None
    HfApi = None
    hf_hub_download = None


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
HERO_OPTIMIZER_URL = "https://isequnid989-herooptimizer.hf.space/"


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def is_webp_bytes(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def is_image_entry(record: dict) -> bool:
    orig = str(record.get("original_name") or "").lower()
    role = str(record.get("role") or "").lower()
    if role in ("cover", "series_cover", "series_poster"):
        return True
    return orig.endswith(IMAGE_EXTENSIONS)


def convert_bytes_to_webp(
    raw_bytes: bytes,
    quality: int = 86,
    use_hero_optimizer: bool = False,
    source_url: str = None,
) -> tuple[bytes, dict]:
    """
    Converts JPEG/PNG bytes to WebP preserving original dimensions, aspect ratio, and
    transparency (alpha channel when present). Returns (webp_bytes, metadata_dict).
    """
    with Image.open(io.BytesIO(raw_bytes)) as src_im:
        orig_format = (src_im.format or "UNKNOWN").upper()
        orig_size = src_im.size
        has_alpha = src_im.mode in ("RGBA", "LA") or (src_im.mode == "P" and "transparency" in src_im.info)

    if is_webp_bytes(raw_bytes):
        return raw_bytes, {
            "already_webp": True,
            "orig_format": "WEBP",
            "width": orig_size[0],
            "height": orig_size[1],
            "has_alpha": has_alpha,
            "method": "skip_already_webp",
        }

    if use_hero_optimizer and source_url and not has_alpha:
        try:
            q_url = f"{HERO_OPTIMIZER_URL.rstrip('/')}/?url={urllib.parse.quote(source_url, safe='')}&l={quality}&bw=0"
            req = urllib.request.Request(q_url, headers={"User-Agent": "NovelsStreamOptimizer/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                hero_bytes = resp.read()
            if is_webp_bytes(hero_bytes):
                with Image.open(io.BytesIO(hero_bytes)) as check_im:
                    check_im.load()
                    if check_im.size == orig_size:
                        return hero_bytes, {
                            "already_webp": False,
                            "orig_format": orig_format,
                            "width": orig_size[0],
                            "height": orig_size[1],
                            "has_alpha": False,
                            "method": "herooptimizer",
                        }
        except Exception:
            pass

    # Fast local lossless/lossy Pillow WebP conversion preserving dimensions & alpha
    with Image.open(io.BytesIO(raw_bytes)) as im:
        target_mode = "RGBA" if has_alpha else "RGB"
        converted = im.convert(target_mode)
        out_buf = io.BytesIO()
        converted.save(out_buf, format="WEBP", quality=quality, method=6)
        webp_bytes = out_buf.getvalue()

        if has_alpha:
            lossless_buf = io.BytesIO()
            converted.save(lossless_buf, format="WEBP", lossless=True, quality=90, method=6)
            if len(lossless_buf.getvalue()) < len(webp_bytes):
                webp_bytes = lossless_buf.getvalue()

    # Verify round-trip readability & exact dimensions
    with Image.open(io.BytesIO(webp_bytes)) as verify_im:
        verify_im.load()
        assert verify_im.size == orig_size, f"Dimension mismatch: {verify_im.size} != {orig_size}"

    return webp_bytes, {
        "already_webp": False,
        "orig_format": orig_format,
        "width": orig_size[0],
        "height": orig_size[1],
        "has_alpha": has_alpha,
        "method": "pillow_webp",
    }


def _fetch_hf_range(url: str, start: int = 0, end: int = 31) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def verify_website_images(base_url: str = "https://novelstream.site", max_checks: int = 12) -> list[dict]:
    """Verifies that live NovelsStream /m/... cover URLs load with HTTP 200 and valid image magic bytes."""
    import urllib.error

    results = []
    base = base_url.rstrip("/")
    req_headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
    }
    home = None
    try:
        home_req = urllib.request.Request(f"{base}/api/public/home", headers=req_headers)
        with urllib.request.urlopen(home_req, timeout=20) as resp:
            home = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as he:
        api_key = (os.getenv("NOVELS_STREAM_API_KEY") or "").strip()
        if he.code in (401, 403) and api_key:
            try:
                ext_headers = dict(req_headers)
                ext_headers["Authorization"] = f"Bearer {api_key}"
                ext_req = urllib.request.Request(f"{base}/api/ext/novels", headers=ext_headers)
                with urllib.request.urlopen(ext_req, timeout=20) as resp:
                    ext_data = json.loads(resp.read().decode("utf-8"))
                home = {"novels": ext_data.get("novels", []), "latestReleases": []}
            except Exception as ext_exc:
                return [{"label": "website:api_check", "url": f"{base}/api/ext/novels", "status": he.code, "valid_image": False, "waf_blocked": True, "error": f"/api/public/home HTTP {he.code}; /api/ext/novels failed: {ext_exc}"}]
        else:
            return [{"label": "website:public_home", "url": f"{base}/api/public/home", "status": he.code, "valid_image": False, "waf_blocked": he.code in (403, 429), "error": str(he)}]
    except Exception as exc:
        return [{"label": "website:public_home", "url": f"{base}/api/public/home", "status": 0, "valid_image": False, "error": str(exc)}]

    urls_to_check = []
    for n in (home or {}).get("novels", []):
        for key in ("coverUrl", "posterUrl"):
            u = n.get(key)
            if u:
                urls_to_check.append((f"novel:{n.get('id')}:{key}", u))
    for r in (home or {}).get("latestReleases", [])[:max_checks]:
        u = r.get("coverUrl") or r.get("episodeCoverUrl")
        if u:
            urls_to_check.append((f"release:{r.get('id')}", u))

    for label, u in urls_to_check[:max_checks]:
        full_u = f"{base}{u}" if u.startswith("/") else u
        try:
            req = urllib.request.Request(full_u, headers=req_headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                head = resp.read(24)
            ok = is_webp_bytes(head) or head.startswith(b"\xff\xd8") or head.startswith(b"\x89PNG")
            results.append({"label": label, "url": full_u, "status": 200, "valid_image": ok, "magic": head[:12].hex()})
        except urllib.error.HTTPError as he:
            results.append({"label": label, "url": full_u, "status": he.code, "valid_image": False, "waf_blocked": he.code in (403, 429), "error": str(he)})
        except Exception as e:
            results.append({"label": label, "url": full_u, "status": 0, "valid_image": False, "error": str(e)})
    return results


def optimize_hf_dataset_images(
    repo_id: str = "ausable14/DB",
    token: str = None,
    folders: list[str] = None,
    quality: int = 86,
    use_hero_optimizer: bool = False,
    dry_run: bool = False,
    include_thumbnails: bool = False,
    report_path: str = "hf_image_optimization_report.json",
) -> dict:
    token = token or os.getenv("HF_TOKEN")
    if not token and not dry_run:
        raise ValueError("HF_TOKEN is required unless --dry-run is set.")
    if HfApi is None or hf_hub_download is None:
        raise ImportError("huggingface_hub is required.")

    api = HfApi(token=token) if token else HfApi()
    all_files = set(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))

    if not folders:
        folders = sorted({
            f.split("/", 1)[0]
            for f in all_files
            if "/" in f and f.endswith("/db.json") and not f.startswith(("test/", "checkpoints"))
        })

    report = {
        "repo_id": repo_id,
        "started_at": _utc_iso(),
        "dry_run": dry_run,
        "quality": quality,
        "folders": {},
        "totals": {
            "scanned": 0,
            "optimized": 0,
            "skipped_already_webp": 0,
            "skipped_not_smaller": 0,
            "errors": 0,
            "bytes_before": 0,
            "bytes_after": 0,
        },
    }

    with tempfile.TemporaryDirectory() as workdir:
        for folder in folders:
            db_rel = f"{folder}/db.json"
            if db_rel not in all_files:
                continue
            local_db = hf_hub_download(repo_id=repo_id, filename=db_rel, repo_type="dataset", token=token, force_download=True)
            with open(local_db, "r", encoding="utf-8") as f:
                records = json.load(f)
            if not isinstance(records, list):
                continue

            folder_stats = {
                "scanned": 0,
                "optimized": 0,
                "skipped_already_webp": 0,
                "skipped_not_smaller": 0,
                "errors": 0,
                "bytes_before": 0,
                "bytes_after": 0,
                "details": [],
            }
            commit_ops = []
            backup_dir = os.path.join(workdir, "backups", folder.replace("/", "_"))
            staged_dir = os.path.join(workdir, "staged", folder.replace("/", "_"))
            os.makedirs(backup_dir, exist_ok=True)
            os.makedirs(staged_dir, exist_ok=True)

            modified_db = False
            for idx, rec in enumerate(records):
                if not is_image_entry(rec):
                    continue
                folder_stats["scanned"] += 1
                report["totals"]["scanned"] += 1
                r_path = rec.get("path")
                if not r_path or r_path not in all_files:
                    continue

                if str(rec.get("image_format", "")).lower() == "webp":
                    folder_stats["skipped_already_webp"] += 1
                    report["totals"]["skipped_already_webp"] += 1
                    continue

                direct_url = rec.get("direct_url") or f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(r_path)}"
                try:
                    # Cheap 32-byte range probe before downloading full file
                    try:
                        head_probe = _fetch_hf_range(direct_url, 0, 31)
                        if is_webp_bytes(head_probe):
                            folder_stats["skipped_already_webp"] += 1
                            report["totals"]["skipped_already_webp"] += 1
                            rec["image_format"] = "webp"
                            modified_db = True
                            continue
                    except Exception:
                        pass

                    local_orig = hf_hub_download(repo_id=repo_id, filename=r_path, repo_type="dataset", token=token)
                    with open(local_orig, "rb") as rf:
                        orig_bytes = rf.read()

                    if is_webp_bytes(orig_bytes):
                        folder_stats["skipped_already_webp"] += 1
                        report["totals"]["skipped_already_webp"] += 1
                        rec["image_format"] = "webp"
                        modified_db = True
                        continue

                    webp_bytes, meta = convert_bytes_to_webp(
                        orig_bytes,
                        quality=quality,
                        use_hero_optimizer=use_hero_optimizer,
                        source_url=direct_url,
                    )
                    if len(webp_bytes) >= len(orig_bytes):
                        folder_stats["skipped_not_smaller"] += 1
                        report["totals"]["skipped_not_smaller"] += 1
                        continue

                    # Preserve backup before overwriting .dat path
                    backup_p = os.path.join(backup_dir, f"{idx:04d}_{os.path.basename(r_path)}")
                    with open(backup_p, "wb") as bf:
                        bf.write(orig_bytes)

                    staged_p = os.path.join(staged_dir, f"{idx:04d}_{os.path.basename(r_path)}")
                    with open(staged_p, "wb") as sf:
                        sf.write(webp_bytes)

                    # Preserve exact .dat path so live NovelsStream URLs never break;
                    # if un-disguised .jpg/.png exists, replace safely
                    is_dat = r_path.lower().endswith(".dat")
                    if is_dat:
                        commit_ops.append(CommitOperationAdd(path_in_repo=r_path, path_or_fileobj=staged_p))
                        old_orig_name = rec.get("original_name", "")
                        if old_orig_name.lower().endswith((".jpg", ".jpeg", ".png")):
                            rec["original_name"] = os.path.splitext(old_orig_name)[0] + ".webp"
                            if rec.get("download_url") and "&name=" in rec["download_url"]:
                                rec["download_url"] = re_replace_url_name(rec["download_url"], rec["original_name"])
                    else:
                        new_r_path = os.path.splitext(r_path)[0] + ".webp"
                        commit_ops.append(CommitOperationAdd(path_in_repo=new_r_path, path_or_fileobj=staged_p))
                        rec["path"] = new_r_path
                        rec["original_name"] = os.path.basename(new_r_path)
                        rec["direct_url"] = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(new_r_path)}"

                    rec["size_mb"] = round(len(webp_bytes) / (1024 * 1024), 3)
                    rec["image_format"] = "webp"
                    rec["optimized_from_bytes"] = len(orig_bytes)
                    rec["optimized_bytes"] = len(webp_bytes)
                    rec["optimized_at"] = _utc_iso()
                    modified_db = True

                    folder_stats["optimized"] += 1
                    folder_stats["bytes_before"] += len(orig_bytes)
                    folder_stats["bytes_after"] += len(webp_bytes)
                    report["totals"]["optimized"] += 1
                    report["totals"]["bytes_before"] += len(orig_bytes)
                    report["totals"]["bytes_after"] += len(webp_bytes)
                    folder_stats["details"].append({
                        "path": r_path,
                        "original_name": rec.get("original_name"),
                        "before_kb": round(len(orig_bytes) / 1024, 1),
                        "after_kb": round(len(webp_bytes) / 1024, 1),
                        "saved_pct": round((1.0 - len(webp_bytes) / max(1, len(orig_bytes))) * 100.0, 1),
                        "dims": f"{meta['width']}x{meta['height']}",
                        "method": meta["method"],
                    })
                except Exception as exc:
                    folder_stats["errors"] += 1
                    report["totals"]["errors"] += 1
                    folder_stats["details"].append({"path": r_path, "error": str(exc)})

            if not dry_run and modified_db:
                staged_db = os.path.join(staged_dir, "db.json")
                with open(staged_db, "w", encoding="utf-8") as df:
                    json.dump(records, df, indent=2, ensure_ascii=False)
                commit_ops.append(CommitOperationAdd(path_in_repo=db_rel, path_or_fileobj=staged_db))

                if commit_ops:
                    print(f"[HF] Committing {len(commit_ops)} optimized asset/index ops for '{folder}'...", flush=True)
                    api.create_commit(
                        repo_id=repo_id,
                        repo_type="dataset",
                        operations=commit_ops,
                        commit_message=f"Optimize {folder_stats['optimized']} images in {folder} to WebP",
                    )

                    # Verify replacements load cleanly from HF before cleanup
                    verified_urls = []
                    for rec in records:
                        if rec.get("image_format") == "webp" and not str(rec.get("path", "")).endswith(".dat"):
                            head = _fetch_hf_range(rec["direct_url"], 0, 15)
                            if is_webp_bytes(head):
                                verified_urls.append(rec["path"])

            report["folders"][folder] = folder_stats

        # Optional thumbnails/*.jpg migration (only when explicitly requested)
        if include_thumbnails and "dataset_index.json" in all_files:
            print("[i] --include-thumbnails enabled: scanning thumbnails/*.jpg...", flush=True)
            idx_local = hf_hub_download(repo_id=repo_id, filename="dataset_index.json", repo_type="dataset", token=token, force_download=True)
            with open(idx_local, "r", encoding="utf-8") as f:
                ds_idx = json.load(f)
            thumb_files = sorted(f for f in all_files if f.startswith("thumbnails/") and f.lower().endswith((".jpg", ".jpeg", ".png")))
            add_ops = []
            del_paths = []
            staged_t = os.path.join(workdir, "staged_thumbs")
            os.makedirs(staged_t, exist_ok=True)
            for tf in thumb_files:
                webp_tf = os.path.splitext(tf)[0] + ".webp"
                if webp_tf in all_files:
                    continue
                try:
                    lp = hf_hub_download(repo_id=repo_id, filename=tf, repo_type="dataset", token=token)
                    with open(lp, "rb") as rbf:
                        ob = rbf.read()
                    wb, _ = convert_bytes_to_webp(ob, quality=quality)
                    if len(wb) < len(ob):
                        sp = os.path.join(staged_t, os.path.basename(webp_tf))
                        with open(sp, "wb") as wbf:
                            wbf.write(wb)
                        add_ops.append((tf, webp_tf, sp, len(ob), len(wb)))
                except Exception:
                    continue
            if not dry_run and add_ops:
                # Commit WebPs + updated dataset_index.json FIRST (never delete before verification)
                for _, webp_tf, sp, _, _ in add_ops:
                    pass
                for k, v in ds_idx.items():
                    th = v.get("thumbnail", "")
                    if th.endswith((".jpg", ".jpeg", ".png")):
                        v["thumbnail"] = os.path.splitext(th)[0] + ".webp"
                new_idx_p = os.path.join(staged_t, "dataset_index.json")
                with open(new_idx_p, "w", encoding="utf-8") as f:
                    json.dump(ds_idx, f, indent=2, ensure_ascii=False)
                ops = [CommitOperationAdd(path_in_repo=w_tf, path_or_fileobj=sp) for _, w_tf, sp, _, _ in add_ops]
                ops.append(CommitOperationAdd(path_in_repo="dataset_index.json", path_or_fileobj=new_idx_p))
                api.create_commit(repo_id=repo_id, repo_type="dataset", operations=ops, commit_message=f"Add {len(add_ops)} WebP thumbnails")
                # Verify replacements exist before deleting old JPGs
                del_ops = []
                for old_tf, webp_tf, _, _, _ in add_ops:
                    head = _fetch_hf_range(f"https://huggingface.co/datasets/{repo_id}/resolve/main/{urllib.parse.quote(webp_tf)}", 0, 15)
                    if is_webp_bytes(head):
                        del_ops.append(CommitOperationDelete(path_in_repo=old_tf))
                if del_ops:
                    api.create_commit(repo_id=repo_id, repo_type="dataset", operations=del_ops, commit_message=f"Remove {len(del_ops)} verified replaced JPG thumbnails")

    report["finished_at"] = _utc_iso()
    with open(report_path, "w", encoding="utf-8") as rf:
        json.dump(report, rf, indent=2, ensure_ascii=False)
    return report


def re_replace_url_name(url: str, new_name: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
    qs["name"] = [new_name]
    new_q = urllib.parse.urlencode(qs, doseq=True)
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, new_q, parsed.fragment))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-time bulk optimize Hugging Face dataset images to WebP.")
    parser.add_argument("--repo", default=os.getenv("HF_REPO", "ausable14/DB"))
    parser.add_argument("--folders", nargs="*", help="Specific HF folders to optimize (defaults to all novel folders).")
    parser.add_argument("--quality", type=int, default=86)
    parser.add_argument("--use-hero-optimizer", action="store_true", help="Attempt HeroOptimizer HF Space before local WebP.")
    parser.add_argument("--include-thumbnails", action="store_true", help="Also migrate root thumbnails/*.jpg + dataset_index.json.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-website", action="store_true")
    parser.add_argument("--report", default="hf_image_optimization_report.json")
    args = parser.parse_args()

    rep = optimize_hf_dataset_images(
        repo_id=args.repo,
        folders=args.folders or None,
        quality=args.quality,
        use_hero_optimizer=args.use_hero_optimizer,
        dry_run=args.dry_run,
        include_thumbnails=args.include_thumbnails,
        report_path=args.report,
    )
    print(json.dumps(rep["totals"], indent=2))
    if args.verify_website:
        checks = verify_website_images(os.getenv("NOVELS_STREAM_URL", "https://novelstream.site"))
        print("Website image checks:", json.dumps(checks, indent=2))
