#!/usr/bin/env python3
"""
Real-time Animated Telegram Progress Bar Tracker for Audio-Only Audiobook Pipeline.
Uses Telegram Bot API editMessageText to provide live progress updates and
[🛑 Cancel Runner] button polling.
"""

import json
import os
import time
import urllib.request


def render_bar(percent: float, length: int = 12) -> str:
    """Generate sleek block progress bar."""
    percent = max(0, min(100, percent))
    filled = int(round(length * percent / 100))
    return ("▰" * filled + "▱" * (length - filled)) + f" {int(percent)}%"


def format_time_duration(seconds: float) -> str:
    """Format seconds into human-readable 'Xh Ym Zs', 'Ym Zs', or 'Zs'."""
    sec = max(0, int(round(seconds)))
    hrs = sec // 3600
    mins = (sec % 3600) // 60
    secs = sec % 60
    if hrs > 0:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class TelegramTracker:
    _instance = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = TelegramTracker()
        return cls._instance

    def __init__(self):
        self.token = (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TG_BOT_TOKEN") or "").strip()
        self.chat_id = (os.environ.get("TELEGRAM_CHAT_ID") or os.environ.get("TG_CHAT_ID") or "").strip()
        self._runner_id = int(os.environ.get("RUNNER_ID") or "1")
        self._batch_label = os.environ.get("BATCH_LABEL") or ""
        self._state_file = f"/tmp/telegram_tracker_state_r{self._runner_id}.json"
        self._message_id = None
        self._start_time = 0
        self._last_edit_time = 0
        self._novel_title = ""
        self._chapter_info = ""
        self._last_update_check = 0
        self._load_state()

    def _load_state(self):
        if os.path.exists(self._state_file):
            try:
                with open(self._state_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self._message_id = data.get("message_id") or self._message_id
                    self._novel_title = data.get("novel_title") or self._novel_title
                    self._chapter_info = data.get("chapter_info") or self._chapter_info
                    self._start_time = data.get("start_time") or self._start_time
                    self._runner_id = data.get("runner_id") or self._runner_id
                    self._batch_label = data.get("batch_label") or self._batch_label
            except Exception:
                pass

    def _save_state(self):
        try:
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "message_id": self._message_id,
                        "novel_title": self._novel_title,
                        "chapter_info": self._chapter_info,
                        "start_time": self._start_time,
                        "runner_id": self._runner_id,
                        "batch_label": self._batch_label,
                    },
                    f,
                )
        except Exception:
            pass

    def _get_cancel_markup(self):
        return {
            "inline_keyboard": [
                [{"text": f"🛑 Cancel Runner #{self._runner_id}", "callback_data": f"cancel_{self._runner_id}"}]
            ]
        }

    def _api_call(self, endpoint: str, payload: dict):
        if not self.token or not self.chat_id:
            return None
        url = f"https://api.telegram.org/bot{self.token}/{endpoint}"
        try:
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def check_for_cancellation(self) -> bool:
        if os.path.exists(f"/tmp/cancel_runner_{self._runner_id}") or os.path.exists("/tmp/cancel_all"):
            return True
        if not self.token:
            return False

        now = time.time()
        if now - self._last_update_check < 10.0:
            return False
        self._last_update_check = now

        try:
            url = f"https://api.telegram.org/bot{self.token}/getUpdates?timeout=0"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            for item in data.get("result", []):
                cb = item.get("callback_query", {})
                msg = item.get("message", {})
                msg_time = msg.get("date", 0)
                cb_time = cb.get("message", {}).get("date", 0)
                update_time = max(msg_time, cb_time)
                if self._start_time and update_time and (update_time < (self._start_time - 10)):
                    continue

                if cb.get("data") == f"cancel_{self._runner_id}":
                    try:
                        ans_url = f"https://api.telegram.org/bot{self.token}/answerCallbackQuery"
                        ans_payload = json.dumps(
                            {"callback_query_id": cb.get("id"), "text": f"🛑 Cancelling Runner #{self._runner_id}..."}
                        ).encode("utf-8")
                        urllib.request.urlopen(
                            urllib.request.Request(ans_url, data=ans_payload, headers={"Content-Type": "application/json"}),
                            timeout=3,
                        )
                    except Exception:
                        pass
                    return True

                txt = msg.get("text", "").strip()
                if txt in [f"/cancel {self._runner_id}", f"/stop {self._runner_id}"]:
                    return True
                if txt in ["/cancel", "/stop"] and self._runner_id == 1 and not self._batch_label:
                    return True
        except Exception:
            pass
        return False

    def start_job(self, novel_title, chapter_info, total_steps="3", runner_id=None, batch_label=None):
        self._novel_title = novel_title
        self._chapter_info = chapter_info
        if runner_id is not None:
            self._runner_id = int(runner_id)
            self._state_file = f"/tmp/telegram_tracker_state_r{self._runner_id}.json"
        if batch_label is not None:
            self._batch_label = str(batch_label)
        self._start_time = time.time()
        self._last_edit_time = time.time()

        bar = render_bar(0)
        runner_tag = f" 🏃 *[Runner #{self._runner_id}]*"
        batch_tag = f" `({self._batch_label})`" if self._batch_label else ""
        text = (
            f"🎧 *Audio-Only Audiobook Pipeline*{runner_tag}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📖 *Novel:* `{novel_title}`{batch_tag}\n"
            f"🎯 *Chapters:* `{chapter_info}`\n\n"
            f"`{bar}`\n\n"
            f"📍 *Stage:* `[1/{total_steps}] 🎙️ TTS Synthesis & Mastering Starting...`\n"
            f"⏱️ *Elapsed:* `0s`\n"
            f"⏳ *ETA:* `Estimating...`\n"
            f"━━━━━━━━━━━━━━━━━━━━━━"
        )
        res = self._api_call(
            "sendMessage",
            {
                "chat_id": self.chat_id,
                "text": text,
                "parse_mode": "Markdown",
                "reply_markup": self._get_cancel_markup(),
            },
        )
        if res and res.get("ok"):
            self._message_id = res["result"]["message_id"]
            self._save_state()

    def update_progress(self, stage_num, stage_name, percent, detail="", force=False, novel_title=None, chapter_info=None):
        if not self._message_id:
            self._load_state()
        if novel_title:
            self._novel_title = novel_title
        if chapter_info:
            self._chapter_info = chapter_info

        if self.check_for_cancellation():
            self.abort_job("Cancelled by user via Telegram")
            raise KeyboardInterrupt(f"Runner #{self._runner_id} cancelled by user")

        now = time.time()
        if not force and (now - self._last_edit_time < 4.0):
            return

        self._last_edit_time = now
        bar = render_bar(percent)
        elapsed_sec = int(now - self._start_time) if self._start_time else 0
        elapsed_str = format_time_duration(elapsed_sec)

        eta_str = "Calculating..."
        clock_str = ""
        if percent > 1 and elapsed_sec > 6:
            total_est = elapsed_sec / (percent / 100.0)
            rem = max(0, int(total_est - elapsed_sec))
            if percent >= 99:
                eta_str = "< 1m (Finalizing)"
            else:
                eta_str = format_time_duration(rem)
                finish_utc = time.strftime("%H:%M UTC", time.gmtime(now + rem))
                clock_str = f" _(~{finish_utc})_"
        elif percent >= 100:
            eta_str = "Completed"

        detail_line = f"\n📊 *Details:* `{detail}`" if detail else ""
        runner_tag = f" 🏃 *[Runner #{self._runner_id}]*"
        batch_tag = f" `({self._batch_label})`" if self._batch_label else ""

        stage_icons = {
            1: "🎙️ TTS & Audio Mastering",
            2: "🏷️ Chapters, Subtitles & Cover",
            3: "🚀 Upload & Complete",
        }
        stage_display = stage_name or stage_icons.get(stage_num, f"Stage {stage_num}")

        text = (
            f"🎧 *Audio-Only Audiobook Pipeline*{runner_tag}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📖 *Novel:* `{self._novel_title or 'Active Novel'}`{batch_tag}\n"
            f"🎯 *Chapters:* `{self._chapter_info or 'In Progress'}`\n\n"
            f"`{bar}`\n\n"
            f"📍 *Stage:* `[{stage_num}/3] {stage_display}`"
            f"{detail_line}\n"
            f"⏱️ *Elapsed:* `{elapsed_str}`\n"
            f"⏳ *ETA:* `{eta_str}`{clock_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━"
        )
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "reply_markup": self._get_cancel_markup(),
        }
        if self._message_id:
            payload["message_id"] = self._message_id
            self._api_call("editMessageText", payload)
        else:
            res = self._api_call("sendMessage", payload)
            if res and res.get("ok"):
                self._message_id = res["result"]["message_id"]

    def abort_job(self, reason="Cancelled"):
        runner_tag = f" [Runner #{self._runner_id}]"
        text = (
            f"🛑 *Audiobook Job Cancelled*{runner_tag}\n\n"
            f"📖 *Novel:* `{self._novel_title}`\n"
            f"🎯 *Chapters:* `{self._chapter_info}`\n\n"
            f"⚠️ *Status:* `{reason}`\n"
            f"⏱️ *Execution Stopped Gracefully.*"
        )
        if self._message_id:
            self._api_call(
                "editMessageText",
                {"chat_id": self.chat_id, "message_id": self._message_id, "text": text, "parse_mode": "Markdown"},
            )
        else:
            self._api_call("sendMessage", {"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"})

    def complete_hf_job(
        self,
        series_title,
        chapter_range,
        aud_dl="",
        aud_hf="",
        aud_size=0,
        cov_dl=None,
        cov_size=0,
        srt_dl=None,
        lrc_dl=None,
        sub_dl=None,
        sub_size=0,
        portal_url="https://huggingface.co/spaces/ausable14/novels-stream",
        vid_dl=None,
        vid_hf=None,
        vid_size=0,
    ):
        bar = render_bar(100)
        runner_tag = f" 🏃 *[Runner #{self._runner_id}]*"
        elapsed_sec = int(time.time() - self._start_time) if self._start_time else 0
        total_time_str = format_time_duration(elapsed_sec)

        links = []
        if aud_dl:
            links.append(f"🎵 [Download Audio ({aud_size} MB)]({aud_dl})")
        if vid_dl and ".zip" in str(vid_dl).lower():
            links.append(f"📦 [Download ZIP Archive ({vid_size} MB)]({vid_dl})")
        if cov_dl:
            links.append(f"🎨 [Download Cover Art ({cov_size} MB)]({cov_dl})")
        if srt_dl:
            links.append(f"📝 [Download SRT]({srt_dl})")
        if lrc_dl:
            links.append(f"🎤 [Download Synced LRC]({lrc_dl})")
        if sub_dl:
            links.append(f"📄 [Download Subtitles JSON ({sub_size} MB)]({sub_dl})")
        if portal_url:
            links.append(f"🌐 [Web Player & Portal]({portal_url})")
        elif aud_hf or vid_hf:
            links.append(f"🌐 [Hugging Face Archive]({aud_hf or vid_hf})")
        links_str = "\n".join(links)

        text = (
            f"🎉 *Audiobook Uploaded to Hugging Face!*{runner_tag}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📖 *Series:* `{series_title}`\n"
            f"🎯 *Chapters:* `{chapter_range}`\n"
            f"⏱️ *Total Execution Time:* `{total_time_str}`\n\n"
            f"`{bar}` ✅ *100% Completed*\n\n"
            f"{links_str}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━"
        )
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": False,
        }
        if self._message_id:
            payload["message_id"] = self._message_id
            self._api_call("editMessageText", payload)
        else:
            self._api_call("sendMessage", payload)

    def complete_telegram_job(self, series_title, chapter_range, details="Delivered directly to Telegram"):
        bar = render_bar(100)
        runner_tag = f" 🏃 *[Runner #{self._runner_id}]*"
        elapsed_sec = int(time.time() - self._start_time) if self._start_time else 0
        total_time_str = format_time_duration(elapsed_sec)
        text = (
            f"🎉 *Audiobook Delivered to Telegram!*{runner_tag}\n"
            f"━━━━━━━━━━━━━━━━━━━━━━\n"
            f"📖 *Series:* `{series_title}`\n"
            f"🎯 *Chapters:* `{chapter_range}`\n"
            f"⏱️ *Total Execution Time:* `{total_time_str}`\n\n"
            f"`{bar}` ✅ *100% Completed*\n\n"
            f"📦 *Status:* `{details}`\n"
            f"━━━━━━━━━━━━━━━━━━━━━━"
        )
        if self._message_id:
            self._api_call(
                "editMessageText",
                {"chat_id": self.chat_id, "message_id": self._message_id, "text": text, "parse_mode": "Markdown"},
            )
        else:
            self._api_call("sendMessage", {"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"})


def notify_job_start(novel, chapters, runner_id=None, batch_label=None):
    TelegramTracker.get_instance().start_job(novel, chapters, runner_id=runner_id, batch_label=batch_label)


def notify_progress(stage_num, stage_name, percent, detail="", force=False, novel=None, chapters=None):
    TelegramTracker.get_instance().update_progress(stage_num, stage_name, percent, detail, force, novel, chapters)


def notify_hf_complete(**kwargs):
    TelegramTracker.get_instance().complete_hf_job(**kwargs)


def notify_telegram_complete(series_title, chapter_range, details="Delivered directly to Telegram"):
    TelegramTracker.get_instance().complete_telegram_job(series_title, chapter_range, details)


def notify_abort(reason="Cancelled"):
    TelegramTracker.get_instance().abort_job(reason)
