#!/usr/bin/env python3
"""
Telegram Bot Control & Monitoring Server for Audio-Only Audiobook Pipeline.
Handles:
- /status: Shows novel state pointers and schedule matrix
- /run [matrix]: Dispatches multi-novel parallel runners
- /upload <novel> <chapters>: Dispatches single novel audio job
- /cancel [id]: Cancels running Kaggle kernel
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

BOT_TOKEN = (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TG_BOT_TOKEN") or "").strip()
ALLOWED_CHAT_ID_RAW = (os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TG_CHAT_ID") or "").strip()
ALLOWED_CHAT_ID = int(ALLOWED_CHAT_ID_RAW) if ALLOWED_CHAT_ID_RAW.lstrip("-").isdigit() else None
KAGGLE_USER = (os.environ.get("KAGGLE_USERNAME") or "mlitus").strip()
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"


def send_message(chat_id, text, parse_mode="Markdown", reply_markup=None):
    if not BOT_TOKEN:
        return None
    try:
        url = f"{API_BASE}/sendMessage"
        payload_dict = {"chat_id": chat_id, "text": text, "parse_mode": parse_mode, "disable_web_page_preview": False}
        if reply_markup:
            payload_dict["reply_markup"] = reply_markup
        req = urllib.request.Request(
            url, data=json.dumps(payload_dict).encode("utf-8"), headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"[!] Error sending message: {e}")
        return None


def answer_callback(callback_id, text=""):
    if not BOT_TOKEN:
        return
    try:
        url = f"{API_BASE}/answerCallbackQuery"
        payload = json.dumps({"callback_query_id": callback_id, "text": text}).encode("utf-8")
        urllib.request.urlopen(
            urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}), timeout=5
        )
    except Exception:
        pass


def cancel_runner_job(runner_id=1, chat_id=None):
    kernel_slug = "audio-mega-audiobook-pipeline" if runner_id == 1 else f"audio-mega-audiobook-pipeline-r{runner_id}"
    try:
        with open(f"/tmp/cancel_runner_{runner_id}", "w", encoding="utf-8") as f:
            f.write(str(time.time()))
    except Exception:
        pass

    res = subprocess.run(["kaggle", "kernels", "cancel", f"{KAGGLE_USER}/{kernel_slug}"], capture_output=True, text=True)
    print(f"[🛑] Cancelled {KAGGLE_USER}/{kernel_slug}: {(res.stdout or '') + (res.stderr or '')}")
    if chat_id:
        send_message(chat_id, f"🛑 *Runner #{runner_id} Cancelled!*\n• *Kernel:* `{KAGGLE_USER}/{kernel_slug}`")


def handle_status(chat_id):
    state_file = "state.json"
    state_info = "State file not found."
    if os.path.exists(state_file):
        try:
            with open(state_file, "r", encoding="utf-8") as f:
                state = json.load(f)
            novels = state.get("novels", {})
            active = state.get("active_novel", "None")
            matrix = state.get("schedule_matrix", [])

            lines = ["📊 *Audio Pipeline Status*\n", f"🌟 *Active Novel:* `{active}`\n", "*📋 Schedule Matrix (24h):*"]
            for m in matrix:
                lines.append(f"• *{m.get('novel')}*: `{m.get('runners')} runners` × `{m.get('chapters_per_video')} chs`")

            lines.append("\n*📖 Novel Chapter Pointers:*")
            for name, details in novels.items():
                lines.append(f"• *{name}*: Next Chapter `{details.get('next_start_episode', 1)}`")
            state_info = "\n".join(lines)
        except Exception as e:
            state_info = f"Error reading state: {e}"

    msg = f"{state_info}\n\n💡 *Commands:*\n`/run` - Trigger schedule matrix\n`/run <matrix>` - Custom matrix\n`/upload <novel> <chapters>` - Single run\n`/cancel [id]` - Abort runner"
    send_message(chat_id, msg)


def handle_run_matrix(chat_id, custom_queue=""):
    import matrix_scheduler

    with open("state.json", "r", encoding="utf-8") as f:
        state = json.load(f)

    runners = matrix_scheduler.parse_queue_string(custom_queue.strip(), state) if custom_queue.strip() else matrix_scheduler.get_runners_from_state(state)
    if not runners:
        send_message(chat_id, "⚠️ No runners found in schedule matrix.")
        return

    summary = "\n".join([f"• *Runner #{r['runner_id']}*: {r['novel']} (Ch {r['chapters']}) [{r['batch_label']}]" for r in runners])
    send_message(chat_id, f"🚀 *Triggering {len(runners)} Audio Runners (Kaggle CPU):*\n\n{summary}")

    def _run_all():
        for r in runners:
            res = subprocess.run(
                [
                    sys.executable, "trigger_kaggle.py",
                    "--runner-id", str(r["runner_id"]),
                    "--batch-label", r["batch_label"],
                    "--novel", r["novel"],
                    "--chapters", r["chapters"],
                    "--count", str(r["count"]),
                    "--upload-target", "hf",
                    "--mode", "audio_only",
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "Unknown error").strip()[:300]
                send_message(chat_id, f"❌ *Runner #{r['runner_id']} ({r['novel']}) dispatch failed:* `{detail}`")
            time.sleep(2)

    threading.Thread(target=_run_all, daemon=True).start()


def handle_upload(chat_id, text):
    parts = text.strip().split()
    if len(parts) < 2:
        send_message(chat_id, "⚠️ *Usage:* `/upload <novel_name> <chapters>`")
        return

    remainder = " ".join(parts[1:])
    target = "hf"
    for opt in ["telegram", "tg", "hf", "huggingface", "none", "patreon", "local"]:
        if f"--{opt}" in text.lower() or f"-target {opt}" in text.lower() or f"-dest {opt}" in text.lower():
            target = opt
            remainder = re.sub(rf"--(target|dest)\s+{opt}|--{opt}", "", remainder, flags=re.I).strip()
            break

    if '"' in remainder:
        subparts = remainder.split('"')
        novel_name = subparts[1].strip()
        chapters = "".join(subparts[2:]).strip()
    else:
        tokens = remainder.split()
        if len(tokens) > 1 and any(c.isdigit() for c in tokens[-1]):
            chapters = tokens[-1]
            novel_name = " ".join(tokens[:-1])
        else:
            novel_name, chapters = remainder, ""

    count = 20
    if "-" in chapters:
        try:
            s, e = chapters.split("-")
            count = int(e) - int(s) + 1
        except Exception:
            pass

    send_message(chat_id, f"🚀 *Triggering Audio Pipeline (Kaggle CPU):*\n📖 `{novel_name or 'Active Novel'}` | 🎯 `{chapters or 'Auto'}` | 📤 `{target.upper()}`")
    cmd = [sys.executable, "trigger_kaggle.py", "--upload-target", target, "--mode", "audio_only"]
    if novel_name:
        cmd.extend(["--novel", novel_name])
    if chapters:
        cmd.extend(["--chapters", chapters, "--count", str(count)])

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate(timeout=60)
    if proc.returncode == 0:
        send_message(chat_id, f"✅ *Dispatched!* [Monitor on Kaggle](https://www.kaggle.com/code/{KAGGLE_USER}/audio-mega-audiobook-pipeline)")
    else:
        err_detail = (err or out or "Unknown dispatch error").strip()
        send_message(chat_id, f"❌ *Dispatch Error:* `{err_detail[:300]}`")


def main():
    if not BOT_TOKEN or ALLOWED_CHAT_ID is None:
        print("[✗] TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars are required.")
        sys.exit(1)

    print(f"[*] Starting Audio Pipeline Telegram Bot (Allowed Chat ID: {ALLOWED_CHAT_ID})...")
    offset = 0
    while True:
        try:
            url = f"{API_BASE}/getUpdates?offset={offset}&timeout=20"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("result", []):
                offset = item["update_id"] + 1
                cb = item.get("callback_query")
                if cb:
                    cb_data = cb.get("data", "")
                    if cb_data.startswith("cancel_"):
                        r_id_str = cb_data.replace("cancel_", "")
                        r_id = int(r_id_str) if r_id_str.isdigit() else 1
                        answer_callback(cb.get("id"), f"🛑 Cancelling Runner #{r_id}...")
                        cancel_runner_job(r_id, cb.get("message", {}).get("chat", {}).get("id"))
                    continue

                msg = item.get("message", {})
                chat_id = msg.get("chat", {}).get("id")
                if chat_id != ALLOWED_CHAT_ID:
                    continue

                doc = msg.get("document")
                if doc:
                    file_id = doc.get("file_id")
                    file_name = doc.get("file_name", "uploaded_novel.zip")
                    gf_req = urllib.request.Request(f"{API_BASE}/getFile?file_id={file_id}", headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(gf_req, timeout=15) as resp:
                        file_path = json.loads(resp.read().decode("utf-8")).get("result", {}).get("file_path")
                    if file_path:
                        dest = os.path.join(os.path.abspath("./novel"), file_name)
                        urllib.request.urlretrieve(f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}", dest)
                        send_message(chat_id, f"✅ Saved `{file_name}` into `./novel/`.")
                    continue

                text = msg.get("text", "").strip()
                if not text:
                    continue
                if text.startswith(("/start", "/help")):
                    send_message(chat_id, "🤖 *Audio Audiobook Bot*\n• `/status`\n• `/run [matrix]`\n• `/upload <novel> <chapters>`\n• `/cancel [id]`")
                elif text.startswith("/status"):
                    handle_status(chat_id)
                elif text.startswith("/run"):
                    handle_run_matrix(chat_id, text[4:].strip())
                elif text.startswith("/upload"):
                    handle_upload(chat_id, text)
                elif text.startswith(("/cancel", "/stop")):
                    parts = text.split()
                    r_id = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
                    cancel_runner_job(r_id, chat_id)
                else:
                    send_message(chat_id, "❓ Unknown command. Type `/help`.")
        except Exception:
            time.sleep(3)


if __name__ == "__main__":
    main()
