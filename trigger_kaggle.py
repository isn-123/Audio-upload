#!/usr/bin/env python3
"""
Trigger & Orchestrate Audio-Only Mega-Audiobook Synthesis on Kaggle Cloud.
Uses unlimited Kaggle CPU runners by default (no GPU quota burned) with optional --gpu flag.
"""

import argparse
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time

try:
    import six
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "six"], check=False)


def get_github_token() -> str:
    """Retrieves GitHub PAT from environment."""
    return (os.environ.get("GH_PAT") or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def _select_font_files_for_bundle(fonts_dir: str, novel_name: str = "") -> list[str]:
    """Selects lightweight font filenames for Kaggle bundle, skipping bulky apt-installed DejaVu fonts."""
    if not os.path.isdir(fonts_dir):
        return []
    candidates = [
        fn for fn in sorted(os.listdir(fonts_dir))
        if fn.lower().endswith((".ttf", ".otf")) and not fn.lower().startswith("dejavu")
    ]
    if novel_name:
        target_slug = re.sub(r"[^a-z0-9]+", "", novel_name.lower())
        matched = [
            fn for fn in candidates
            if target_slug and target_slug in re.sub(r"[^a-z0-9]+", "", os.path.splitext(fn)[0].lower())
        ]
        if matched:
            return matched
    return [fn for fn in candidates if os.path.getsize(os.path.join(fonts_dir, fn)) <= 70_000]


def build_engine_code_bundle(
    repo_dir: str = ".",
    novel_name: str = "",
    mode: str = "audio_only",
    max_b64_bytes: int = 450_000,
) -> str:
    """Packs compact runtime Python modules, configs, and matching font into a base64 .tar.gz fallback."""
    root = os.path.abspath(repo_dir)
    is_reconstruct = (mode == "reconstruct")
    skip_py = {"trigger_kaggle.py", "telegram_bot.py", "optimize_hf_images.py"}
    if not is_reconstruct:
        skip_py.add("reconstruct_audiobooks.py")

    selected_fonts = set(_select_font_files_for_bundle(os.path.join(root, "fonts"), novel_name=novel_name))

    def _pack(include_fonts: bool, include_audits: bool, extra_skip: set[str]) -> str:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for dirpath, dirnames, filenames in os.walk(root):
                rel_dir = os.path.relpath(dirpath, root)
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if d not in {
                        ".git", "__pycache__", ".pytest_cache", ".mypy_cache",
                        "output", "output_covers", "chapters", "completed",
                        "tests", "node_modules", "novel",
                    }
                ]
                for fn in sorted(filenames):
                    full_p = os.path.join(dirpath, fn)
                    rel_p = fn if rel_dir == "." else os.path.join(rel_dir, fn)
                    rel_norm = rel_p.replace("\\", "/")
                    inc = False
                    if rel_dir == "." and fn not in extra_skip and (
                        fn.endswith(".py") or fn in ("requirements.txt", "config.json", "state.json")
                    ):
                        inc = True
                    elif include_fonts and rel_norm.startswith("fonts/") and fn in selected_fonts:
                        inc = True
                    elif include_audits and is_reconstruct and rel_norm.startswith("audits/") and fn.lower().endswith(".json") and os.path.getsize(full_p) <= 300_000:
                        inc = True
                    if inc and os.path.isfile(full_p):
                        tf.add(full_p, arcname=rel_norm)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    b64 = _pack(include_fonts=True, include_audits=is_reconstruct, extra_skip=skip_py)
    if len(b64) > max_b64_bytes:
        b64 = _pack(include_fonts=True, include_audits=False, extra_skip=skip_py)
    if len(b64) > max_b64_bytes:
        b64 = _pack(include_fonts=False, include_audits=False, extra_skip=skip_py)
    return b64


def build_kaggle_cell1_source(
    repo_clone_url: str,
    engine_dir: str,
    config_json: str,
    state_json: str,
    kaggle_api_token: str,
    kaggle_user: str,
    gh_token: str,
    gh_repo_slug: str,
    api_key: str,
    runner_id: int,
    batch_label: str,
    upload_target: str,
    hf_token: str,
    hf_repo: str,
    hf_folder: str,
    novels_stream_api_key: str,
    novels_stream_url: str,
    tg_api_id: str,
    tg_api_hash: str,
    tg_bot_token: str,
    tg_chat_id: str,
    engine_bundle_b64: str = "",
) -> list[str]:
    """Builds Kaggle Cell 1 script with embedded tarball fallback when private git clone fails."""
    has_token = bool(gh_token and "@" in repo_clone_url)
    chunk_size = 4000
    bundle_chunks = [
        engine_bundle_b64[i:i + chunk_size]
        for i in range(0, len(engine_bundle_b64), chunk_size)
    ] if engine_bundle_b64 else []
    bundle_expr = (
        "ENGINE_BUNDLE_B64 = ''.join([\n"
        + "".join(f"    {json.dumps(ch)},\n" for ch in bundle_chunks)
        + "])\n"
        if bundle_chunks
        else "ENGINE_BUNDLE_B64 = ''\n"
    )
    return [
        "import base64, io, os, sys, subprocess, tarfile\n",
        f"clone_url = {json.dumps(repo_clone_url)}\n",
        f"has_clone_token = {'True' if has_token else 'False'}\n",
        f"target_dir = {json.dumps(engine_dir)}\n",
        bundle_expr,
        "if os.path.exists(target_dir):\n",
        '    subprocess.run(["git", "-C", target_dir, "fetch", "--depth", "1", "origin", "main"], check=False)\n',
        '    subprocess.run(["git", "-C", target_dir, "reset", "--hard", "origin/main"], check=False)\n',
        "else:\n",
        "    cloned = False\n",
        "    clone_err = ''\n",
        "    if has_clone_token:\n",
        '        r = subprocess.run(["git", "clone", "--depth", "1", clone_url, target_dir], capture_output=True, text=True)\n',
        "        cloned = (r.returncode == 0)\n",
        "        clone_err = (r.stderr or r.stdout or '').strip()\n",
        "    if not cloned:\n",
        "        if ENGINE_BUNDLE_B64:\n",
        "            os.makedirs(target_dir, exist_ok=True)\n",
        "            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(ENGINE_BUNDLE_B64)), mode='r:gz') as tf:\n",
        "                tf.extractall(target_dir)\n",
        '            print(f"[!] git clone unavailable ({clone_err[:120] or \'no GH_PAT\'}); extracted embedded engine bundle into {target_dir}")\n',
        "        else:\n",
        '            raise RuntimeError("Git clone failed: " + clone_err)\n',
        "os.chdir(target_dir)\n",
        "sys.path.insert(0, target_dir)\n",
        'with open("config.json", "w") as f:\n    f.write(' + json.dumps(config_json) + ")\n",
        'with open("state.json", "w") as f:\n    f.write(' + json.dumps(state_json) + ")\n",
        'kaggle_dir = os.path.expanduser("~/.kaggle")\n',
        "os.makedirs(kaggle_dir, exist_ok=True)\n",
        'with open(os.path.join(kaggle_dir, "access_token"), "w") as f:\n    f.write(' + json.dumps(kaggle_api_token) + ' + "\\n")\n',
        'os.chmod(os.path.join(kaggle_dir, "access_token"), 0o600)\n',
        f'os.environ["KAGGLE_API_TOKEN"] = {json.dumps(kaggle_api_token)}\n',
        f'os.environ["KAGGLE_USERNAME"] = {json.dumps(kaggle_user)}\n',
        f'os.environ["GH_PAT"] = {json.dumps(gh_token)}\n',
        f'os.environ["GH_REPO_SLUG"] = {json.dumps(gh_repo_slug)}\n',
        f'os.environ["FISH_AUDIO_API_KEY"] = {json.dumps(api_key)}\n',
        f'os.environ["RUNNER_ID"] = {json.dumps(str(runner_id))}\n',
        f'os.environ["BATCH_LABEL"] = {json.dumps(batch_label)}\n',
        f'os.environ["UPLOAD_TARGET"] = {json.dumps(upload_target)}\n',
        f'os.environ["HF_TOKEN"] = {json.dumps(hf_token)}\n',
        f'os.environ["HF_REPO"] = {json.dumps(hf_repo)}\n',
        f'os.environ["HF_FOLDER"] = {json.dumps(hf_folder)}\n',
        f'os.environ["NOVELS_STREAM_API_KEY"] = {json.dumps(novels_stream_api_key)}\n',
        f'if {json.dumps(novels_stream_url)}: os.environ["NOVELS_STREAM_URL"] = {json.dumps(novels_stream_url)}\n',
        f'os.environ["TG_API_ID"] = {json.dumps(tg_api_id)}\n',
        f'os.environ["TELEGRAM_API_ID"] = {json.dumps(tg_api_id)}\n',
        f'os.environ["TG_API_HASH"] = {json.dumps(tg_api_hash)}\n',
        f'os.environ["TELEGRAM_API_HASH"] = {json.dumps(tg_api_hash)}\n',
        f'os.environ["TELEGRAM_BOT_TOKEN"] = {json.dumps(tg_bot_token)}\n',
        f'os.environ["TELEGRAM_CHAT_ID"] = {json.dumps(tg_chat_id)}\n',
        'print("[✓] Audio engine & credentials ready!")\n',
    ]


def main():
    parser = argparse.ArgumentParser(description="Trigger Kaggle Audio-Only Audiobook Pipeline.")
    parser.add_argument("-r", "--runner-id", type=int, default=1, help="Unique Runner ID.")
    parser.add_argument("-b", "--batch-label", default="", help="Batch label (e.g. '1/2').")
    parser.add_argument("-n", "--novel", default="", help="Target novel name.")
    parser.add_argument("-c", "--chapters", default="", help="Target chapters spec (e.g. '81-100').")
    parser.add_argument("-k", "--count", type=int, default=0, help="Chapters per audio compilation.")
    parser.add_argument("--upload-target", "--target", "--dest", default=os.getenv("UPLOAD_TARGET", "hf"), choices=["hf", "huggingface", "telegram", "tg", "none", "patreon", "local"], help="Upload destination target.")
    parser.add_argument("-m", "--mode", default="audio_only", choices=["audio_only", "part_audio", "part_render", "stitch_only", "full", "reconstruct"], help="Pipeline execution mode.")
    parser.add_argument("--part-num", type=int, default=None, help="Part number for this runner.")
    parser.add_argument("--total-parts", type=int, default=None, help="Total parallel parts.")
    parser.add_argument("--full-chapter-range", default="", help="Complete chapter range for master stitch.")
    parser.add_argument("--final-target", default="hf", help="Final upload target after stitch.")
    parser.add_argument("--parts", default="", help="Part filter for reconstruct mode (e.g. '1-17' or '19-34').")
    parser.add_argument("--whisper-model", default="tiny.en", help="Whisper model for reconstruct mode.")
    parser.add_argument("--chapters-zip", default="", help="Optional ZIP URL/path for reconstruct mode.")
    parser.add_argument("--audit-only", action="store_true", help="Audit alignment without HF upload in reconstruct mode.")
    parser.add_argument("--defer-index", action="store_true", help="Defer db.json/manifest merge in reconstruct mode.")
    parser.add_argument("--slug", default="", help="Artifact/slice slug in reconstruct mode.")
    parser.add_argument("--kernel-slug", default="", help="Explicit Kaggle kernel slug override.")
    parser.add_argument("--output-dir", default="", help="Download Kaggle kernel outputs/logs to this directory when --wait completes.")
    parser.add_argument("--attach-only", action="store_true", help="Do not push a new version; attach and wait on an already-pushed Kaggle kernel.")
    parser.add_argument("--gpu", action="store_true", default=False, help="Enable Kaggle T4 GPU (e.g. for Whisper alignment).")
    parser.add_argument("--wait", action="store_true", help="Wait and stream kernel status until completion.")
    parser.add_argument("--no-sync", action="store_true", help="Skip NovelsStream sync inside Kaggle notebook.")
    parser.add_argument("--chapters-per-zip", type=int, default=int(os.getenv("CHAPTERS_PER_ZIP", "50") or "50"), help="Maximum chapters packed per Hugging Face ZIP bundle.")
    parser.add_argument("-p", "--privacy", default="private", help=argparse.SUPPRESS)
    parser.add_argument("--playlist-name", default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    runner_id = args.runner_id
    batch_label = args.batch_label.strip()
    mode = "part_audio" if args.mode == "part_render" else args.mode

    part_num = args.part_num
    total_parts = args.total_parts
    if (not part_num or not total_parts) and batch_label and "/" in batch_label:
        parts_split = batch_label.split("/")
        try:
            part_num = part_num or int(parts_split[0])
            total_parts = total_parts or int(parts_split[1])
        except Exception:
            pass
    part_num = part_num or runner_id
    total_parts = total_parts or 1
    full_chapter_range = args.full_chapter_range.strip() or args.chapters.strip()
    final_target = args.final_target.strip() or args.upload_target

    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    api_key = os.environ.get("FISH_AUDIO_API_KEY") or cfg.get("api_key") or ""
    cfg["api_key"] = api_key
    config_json = json.dumps(cfg, indent=2)

    with open("state.json", "r", encoding="utf-8") as f:
        state_json = json.dumps(json.load(f), indent=2)

    novel_name = args.novel.strip()
    chapters = args.chapters.strip()
    count = args.count if args.count > 0 else (20 if chapters else 10)
    chapter_by_chapter = bool(cfg.get("chapter_by_chapter", True))
    upload_batch_size = 1 if (chapter_by_chapter and mode != "part_audio") else count
    upload_target = args.upload_target
    hf_token = (os.environ.get("HF_TOKEN") or "").strip()
    hf_repo = (os.environ.get("HF_REPO") or "ausable14/DB").strip()
    hf_folder = os.environ.get("HF_FOLDER", "").strip()
    novels_stream_api_key = (os.environ.get("NOVELS_STREAM_API_KEY") or "").strip()
    novels_stream_url = (os.environ.get("NOVELS_STREAM_URL") or "").strip()
    trigger_sync = (not args.no_sync) and (os.environ.get("TRIGGER_SYNC", "true").lower().strip() != "false")
    tg_api_id = (os.environ.get("TG_API_ID") or os.environ.get("TELEGRAM_API_ID") or "").strip()
    tg_api_hash = (os.environ.get("TG_API_HASH") or os.environ.get("TELEGRAM_API_HASH") or "").strip()
    tg_bot_token = (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TG_BOT_TOKEN") or "").strip()
    tg_chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TG_CHAT_ID") or "").strip()
    kaggle_api_token = (os.environ.get("KAGGLE_API_TOKEN") or "").strip()
    kaggle_user = (os.environ.get("KAGGLE_USERNAME") or "mlitus").strip()
    gh_repo_slug = (os.environ.get("GH_REPO_SLUG") or "isn-123/Audio-upload").strip()

    kaggle_dir = os.path.expanduser("~/.kaggle")
    token_path = os.path.join(kaggle_dir, "access_token")
    if not os.path.exists(token_path) and kaggle_api_token:
        os.makedirs(kaggle_dir, exist_ok=True)
        with open(token_path, "w", encoding="utf-8") as f:
            f.write(kaggle_api_token + "\n")
        os.chmod(token_path, 0o600)

    gh_token = get_github_token()
    if gh_token:
        repo_clone_url = f"https://x-access-token:{gh_token}@github.com/{gh_repo_slug}.git"
    else:
        repo_clone_url = f"https://github.com/{gh_repo_slug}.git"

    is_reconstruct = mode == "reconstruct"
    if args.kernel_slug.strip():
        kernel_slug = args.kernel_slug.strip()
    elif is_reconstruct:
        kernel_slug = f"audio-reconstruct-pipeline-r{runner_id}"
    else:
        kernel_slug = "audio-mega-audiobook-pipeline" if runner_id == 1 else f"audio-mega-audiobook-pipeline-r{runner_id}"
    is_cpu_only = not args.gpu
    engine_dir = "/tmp/engine" if is_reconstruct else "/kaggle/working/engine"
    slug_tag = (args.slug.strip() or f"{novel_name.lower().replace(' ', '-')}-{args.parts.strip() or runner_id}").strip("-") or f"r{runner_id}"

    print(f"🎧 Preparing Kaggle Audio Pipeline [Runner #{runner_id}]:")
    print(f"   📖 Novel:    {novel_name or 'Active from state.json'} {f'({batch_label})' if batch_label else ''}")
    print(f"   🎯 Scope:    {args.parts.strip() if is_reconstruct else (chapters or 'Auto-Schedule')}")
    print(f"   📦 Mode:     {mode} (batch={count})")
    print(f"   📤 Target:   {upload_target.upper()}")
    print(f"   ⚙️ Compute:  {'CPU Unlimited' if is_cpu_only else 'GPU Tesla T4'}")
    print(f"   🏷️ Kernel:   {kaggle_user}/{kernel_slug}")

    engine_bundle_b64 = build_engine_code_bundle(".", novel_name=novel_name, mode=mode)
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "# 🎧 Audio-Only Mega-Audiobook Pipeline (Kaggle Cloud Edition)\n",
                    f"### Generating: {novel_name or 'Active Novel'} | Chapters: {chapters or 'Auto'}\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": build_kaggle_cell1_source(
                    repo_clone_url=repo_clone_url,
                    engine_dir=engine_dir,
                    config_json=config_json,
                    state_json=state_json,
                    kaggle_api_token=kaggle_api_token,
                    kaggle_user=kaggle_user,
                    gh_token=gh_token,
                    gh_repo_slug=gh_repo_slug,
                    api_key=api_key,
                    runner_id=runner_id,
                    batch_label=batch_label,
                    upload_target=upload_target,
                    hf_token=hf_token,
                    hf_repo=hf_repo,
                    hf_folder=hf_folder,
                    novels_stream_api_key=novels_stream_api_key,
                    novels_stream_url=novels_stream_url,
                    tg_api_id=tg_api_id,
                    tg_api_hash=tg_api_hash,
                    tg_bot_token=tg_bot_token,
                    tg_chat_id=tg_chat_id,
                    engine_bundle_b64=engine_bundle_b64,
                ),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": (
                    [
                        "import glob, os, subprocess, sys\n",
                        f"os.chdir({json.dumps(engine_dir)})\n",
                        f'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", {json.dumps(engine_dir + "/requirements.txt")}], check=True)\n',
                        'subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper>=1.0.3", "av>=12.0.0"], check=True)\n',
                        'subprocess.run(["bash", "-lc", "apt-get update -qq && apt-get install -y -qq ffmpeg fonts-dejavu-core libwebp-dev"], check=False)\n',
                        "for sp in sys.path:\n",
                        '    if os.path.isdir(os.path.join(sp, "nvidia")):\n',
                        '        libs = glob.glob(os.path.join(sp, "nvidia", "*", "lib"))\n',
                        "        if libs:\n",
                        '            os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(libs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else []))\n',
                        "try:\n",
                        "    import torch\n",
                        '    print("[GPU]", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")\n',
                        "    if torch.cuda.is_available():\n",
                        "        try:\n",
                        "            from faster_whisper import WhisperModel\n",
                        '            _m = WhisperModel("tiny.en", device="cuda", compute_type="float16")\n',
                        "            del _m\n",
                        "        except Exception as _ce:\n",
                        '            if "cudnn" in str(_ce).lower() or "cublas" in str(_ce).lower():\n',
                        '                print("[!] Installing nvidia-cudnn-cu12 nvidia-cublas-cu12 for CUDA Whisper...", _ce)\n',
                        '                subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nvidia-cudnn-cu12", "nvidia-cublas-cu12"], check=False)\n',
                        "except Exception as exc:\n",
                        '    print("[GPU check]", exc)\n',
                        '!ffmpeg -version | head -n 1\n',
                    ]
                    if is_reconstruct
                    else [
                        "import os\n",
                        'os.chdir("/kaggle/working/engine")\n',
                        "!pip install -q kaggle huggingface_hub\n",
                        "!pip install -q -r /kaggle/working/engine/requirements.txt\n",
                        "!apt-get update -qq && apt-get install -y -qq ffmpeg fonts-dejavu-core\n",
                        "!ffmpeg -version | head -n 1\n",
                    ]
                ),
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "import os, subprocess\n",
                    f"os.chdir({json.dumps(engine_dir)})\n",
                    f"PIPELINE_MODE = {json.dumps(mode)}\n",
                    f"NOVEL_NAME = {json.dumps(novel_name)}\n",
                    f"CHAPTERS = {json.dumps(chapters)}\n",
                    f"EXTRACT_COUNT = {count}\n",
                    f"CHAPTERS_PER_BATCH = {upload_batch_size}\n",
                    f"CHAPTERS_PER_ZIP = {max(1, int(args.chapters_per_zip or 50))}\n",
                    f"UPLOAD_TARGET = {json.dumps(upload_target)}\n",
                    f"RUNNER_ID = {runner_id}\n",
                    f"BATCH_LABEL = {json.dumps(batch_label)}\n",
                    f"RUNNER_PART = {part_num}\n",
                    f"TOTAL_PARTS = {total_parts}\n",
                    f"FULL_CHAPTER_RANGE = {json.dumps(full_chapter_range)}\n",
                    f"FINAL_UPLOAD_TARGET = {json.dumps(final_target)}\n",
                    f"TRIGGER_SYNC = {'True' if trigger_sync else 'False'}\n",
                    'if PIPELINE_MODE not in ("stitch_only", "reconstruct"):\n',
                    f'    extract_cmd = ["python3", "-u", {json.dumps(engine_dir + "/extract_novel_chapters.py")}]\n',
                    '    if NOVEL_NAME: extract_cmd.extend(["--novel", NOVEL_NAME])\n',
                    '    if CHAPTERS: extract_cmd.extend(["--chapters", CHAPTERS])\n',
                    '    if EXTRACT_COUNT: extract_cmd.extend(["--count", str(EXTRACT_COUNT)])\n',
                    "    subprocess.run(extract_cmd, check=True)\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": (
                    [
                        "import os, subprocess\n",
                        f"os.chdir({json.dumps(engine_dir)})\n",
                        f"reconstruct_cmd = [\n"
                        f"    'python3', '-u', {json.dumps(engine_dir + '/reconstruct_audiobooks.py')},\n"
                        f"    '--novel', {json.dumps(novel_name)},\n"
                        f"    '--whisper-model', {json.dumps(args.whisper_model)},\n"
                        f"    '--work-dir', '/tmp/reconstruct_work',\n"
                        f"    '--records-out', {json.dumps(f'/kaggle/working/records_{slug_tag}.json')},\n"
                        f"    '--audit-out', {json.dumps(f'/kaggle/working/audit_{slug_tag}.json')},\n"
                        f"]\n",
                        f"if {json.dumps(args.parts.strip())}: reconstruct_cmd.extend(['--parts', {json.dumps(args.parts.strip())}])\n",
                        f"if {json.dumps(args.chapters_zip.strip())}: reconstruct_cmd.extend(['--chapters-zip', {json.dumps(args.chapters_zip.strip())}])\n",
                        f"if os.path.exists({json.dumps(engine_dir + '/audits/lotm_precomputed.json')}) and 'mysteries' in {json.dumps(novel_name.lower())}: reconstruct_cmd.extend(['--from-audit', {json.dumps(engine_dir + '/audits/lotm_precomputed.json')}])\n",
                        "if " + ("True" if args.defer_index else "False") + ": reconstruct_cmd.append('--defer-index')\n",
                        "if " + ("True" if args.audit_only else "False") + ": reconstruct_cmd.extend(['--audit-only', '--no-upload'])\n",
                        "print('[▶] Running:', ' '.join(reconstruct_cmd))\n",
                        "subprocess.run(reconstruct_cmd, check=True)\n",
                        "print('[✓] Reconstruct complete! Outputs in /kaggle/working:', os.listdir('/kaggle/working'))\n",
                    ]
                    if is_reconstruct
                    else [
                        "import os, subprocess\n",
                        'os.chdir("/kaggle/working/engine")\n',
                        'if PIPELINE_MODE == "stitch_only":\n',
                        '    stitch_cmd = ["python3", "-u", "/kaggle/working/engine/stitch_and_upload.py", "--hf-fetch", "--novel", NOVEL_NAME, "--chapters", FULL_CHAPTER_RANGE or CHAPTERS, "--upload-target", FINAL_UPLOAD_TARGET]\n',
                        '    if not TRIGGER_SYNC: stitch_cmd.append("--no-sync")\n',
                        "    subprocess.run(stitch_cmd, check=True)\n",
                        'elif PIPELINE_MODE == "part_audio" and TOTAL_PARTS > 1:\n',
                        '    part_cmd = ["python3", "-u", "/kaggle/working/engine/generate_and_upload.py", "-i", "/kaggle/working/engine/chapters/", "--upload-target", "hf", "--chapters-per-batch", str(CHAPTERS_PER_BATCH), "--chapters-per-zip", str(CHAPTERS_PER_ZIP), "--runner-id", str(RUNNER_ID), "--batch-label", BATCH_LABEL, "--part", str(RUNNER_PART), "--total-parts", str(TOTAL_PARTS)]\n',
                        '    if NOVEL_NAME: part_cmd.extend(["--series-title", NOVEL_NAME])\n',
                        '    if not TRIGGER_SYNC: part_cmd.append("--no-sync")\n',
                        "    subprocess.run(part_cmd, check=True)\n",
                        "    from stitch_and_upload import check_and_auto_stitch\n",
                        "    check_and_auto_stitch(novel_name=NOVEL_NAME, full_chapter_range=FULL_CHAPTER_RANGE or CHAPTERS, total_parts=TOTAL_PARTS, final_upload_target=FINAL_UPLOAD_TARGET, runner_part=RUNNER_PART)\n",
                        "else:\n",
                        '    audio_cmd = ["python3", "-u", "/kaggle/working/engine/generate_and_upload.py", "-i", "/kaggle/working/engine/chapters/", "--upload-target", UPLOAD_TARGET, "--chapters-per-batch", str(CHAPTERS_PER_BATCH), "--chapters-per-zip", str(CHAPTERS_PER_ZIP), "--runner-id", str(RUNNER_ID), "--batch-label", BATCH_LABEL]\n',
                        '    if NOVEL_NAME: audio_cmd.extend(["--series-title", NOVEL_NAME])\n',
                        '    if not TRIGGER_SYNC: audio_cmd.append("--no-sync")\n',
                        "    subprocess.run(audio_cmd, check=True)\n",
                        'print("[✓] Audio pipeline complete!")\n',
                    ]
                ),
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12.12"},
            "accelerator": "none" if is_cpu_only else "GPU",
            "kaggle": {
                "accelerator": "none" if is_cpu_only else "nvidiaTeslaT4",
                "dataSources": [],
                "dockerImageVersionId": 31329,
                "isInternetEnabled": True,
                "language": "python",
                "sourceType": "notebook",
                "isGpuEnabled": not is_cpu_only,
            },
        },
        "nbformat": 4,
        "nbformat_minor": 2,
    }

    if not args.attach_only:
        kernel_dir = os.path.join(tempfile.gettempdir(), f"kaggle_audio_deploy_{runner_id}_{kernel_slug}")
        os.makedirs(kernel_dir, exist_ok=True)
        kernel_file = os.path.join(kernel_dir, f"{kernel_slug}.ipynb")
        with open(kernel_file, "w", encoding="utf-8") as f:
            json.dump(notebook, f, indent=1)

        meta = {
            "id": f"{kaggle_user}/{kernel_slug}",
            "title": f"Audio Reconstruct Pipeline R{runner_id}" if is_reconstruct else (f"Audio Mega Audiobook Pipeline R{runner_id}" if runner_id > 1 else "Audio Mega Audiobook Pipeline"),
            "code_file": f"{kernel_slug}.ipynb",
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": not is_cpu_only,
            "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        with open(os.path.join(kernel_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        res = subprocess.run(["kaggle", "kernels", "push", "-p", kernel_dir], capture_output=True, text=True)
        out_msg = (res.stdout or "") + (res.stderr or "")
        print(out_msg)

        if not is_cpu_only and ("quota" in out_msg.lower() or "maximum" in out_msg.lower() or res.returncode != 0):
            print("[!] GPU unavailable/quota reached. Falling back to unlimited CPU...", flush=True)
            notebook["metadata"]["accelerator"] = "none"
            notebook["metadata"]["kaggle"]["accelerator"] = "none"
            notebook["metadata"]["kaggle"]["isGpuEnabled"] = False
            meta["enable_gpu"] = False
            with open(kernel_file, "w", encoding="utf-8") as f:
                json.dump(notebook, f, indent=1)
            with open(os.path.join(kernel_dir, "kernel-metadata.json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            res = subprocess.run(["kaggle", "kernels", "push", "-p", kernel_dir], capture_output=True, text=True)
            out_msg = (res.stdout or "") + (res.stderr or "")
            print(out_msg)
            if res.returncode != 0:
                sys.exit(1)
        elif res.returncode != 0:
            sys.exit(1)

        m_url = re.search(r"https?://(?:www\.)?kaggle\.com/code/([^/\s]+)/([^\s/?#]+)", out_msg)
        if m_url:
            kaggle_user, kernel_slug = m_url.group(1), m_url.group(2)

        print(f"✨ Dispatched Kaggle Runner #{runner_id}: https://www.kaggle.com/code/{kaggle_user}/{kernel_slug}")
    else:
        print(f"🔗 Attaching to existing Kaggle Runner #{runner_id}: https://www.kaggle.com/code/{kaggle_user}/{kernel_slug}")

    if args.wait:
        start_time = time.time()
        last_status = ""
        poll_interval = 30 if is_reconstruct else 15
        final_status = ""
        consecutive_poll_errs = 0
        first_poll = True
        while True:
            if not first_poll:
                time.sleep(poll_interval)
            first_poll = False
            status_res = subprocess.run(["kaggle", "kernels", "status", f"{kaggle_user}/{kernel_slug}"], capture_output=True, text=True)
            status = (status_res.stdout or status_res.stderr or "").strip()
            if status_res.returncode != 0:
                consecutive_poll_errs += 1
                print(f"[{int(time.time() - start_time)}s] status poll error ({consecutive_poll_errs}/6): {status}", flush=True)
                if consecutive_poll_errs >= 6:
                    final_status = f"POLL_ERROR: {status}"
                    break
                continue
            consecutive_poll_errs = 0
            if status and status != last_status:
                print(f"[{int(time.time() - start_time)}s] {status}", flush=True)
                last_status = status
            upper = status.upper()
            if "COMPLETE" in upper:
                final_status = "COMPLETE"
                break
            if any(tok in upper for tok in ("KERNELWORKERSTATUS.ERROR", "KERNELWORKERSTATUS.CANCELLED", "STATUS.ERROR", "STATUS.CANCEL")):
                final_status = upper
                break

        if args.output_dir.strip():
            os.makedirs(args.output_dir.strip(), exist_ok=True)
            dl_res = subprocess.run(
                ["kaggle", "kernels", "output", f"{kaggle_user}/{kernel_slug}", "-p", args.output_dir.strip()],
                capture_output=True,
                text=True,
            )
            print(dl_res.stdout or dl_res.stderr, flush=True)
            if final_status != "COMPLETE":
                for root_d, _, fns in os.walk(args.output_dir.strip()):
                    for fn in sorted(fns):
                        if fn.endswith(".log"):
                            lp = os.path.join(root_d, fn)
                            try:
                                tail = open(lp, "r", encoding="utf-8", errors="replace").read()[-4000:]
                                print(f"\n--- Tail of {fn} ---\n{tail}\n", flush=True)
                            except Exception:
                                pass

        if final_status != "COMPLETE":
            print(f"[✗] Kaggle Runner #{runner_id} ended with status: {final_status}", flush=True)
            sys.exit(1)


if __name__ == "__main__":
    main()
