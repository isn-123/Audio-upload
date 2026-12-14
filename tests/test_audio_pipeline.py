#!/usr/bin/env python3
"""Comprehensive unit & integration tests for Audio-upload pipeline."""

import array
import io
import json
import math
import os
import struct
import sys
import tempfile
import types
import unittest
import wave
from unittest.mock import MagicMock, patch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Allow tests to execute in minimal Python environments without third-party wheels installed
if "requests" not in sys.modules:
    req_stub = types.ModuleType("requests")
    req_stub.RequestException = Exception
    req_stub.post = MagicMock()
    req_stub.get = MagicMock()
    sys.modules["requests"] = req_stub

if "bs4" not in sys.modules:
    bs4_stub = types.ModuleType("bs4")
    class _FakeSoup:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return []
        def find_all(self, *args, **kwargs):
            return []
        def find(self, *args, **kwargs):
            return None
        def get_text(self):
            return ""
    bs4_stub.BeautifulSoup = _FakeSoup
    sys.modules["bs4"] = bs4_stub

import audio_mastering
import audio_utils
import audiobook_generator as ag
import generate_and_upload as gau
import hf_uploader
import matrix_scheduler
import stitch_and_upload as sau
import telegram_tracker
import telegram_uploader as tu


def _make_sine_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 48000, freq: float = 220.0, amp: int = 8000) -> bytes:
    num_frames = int(round(duration_sec * sample_rate))
    samples = array.array(
        "h",
        (int(amp * math.sin(2.0 * math.pi * freq * i / sample_rate)) for i in range(num_frames)),
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


def _make_silent_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 48000) -> bytes:
    return _make_sine_wav_bytes(duration_sec=duration_sec, sample_rate=sample_rate, amp=0)


class TestTextCleaningAndExpressions(unittest.TestCase):
    def test_narration_expansions_and_dates(self):
        raw = "Sunny gained +50 Strength, 100%, Rank G+, Rank F-, HP: 100/100!"
        cleaned = ag.clean_text(raw)
        self.assertIn("plus 50 Strength", cleaned)
        self.assertIn("100 percent", cleaned)
        self.assertIn("Rank G plus", cleaned)
        self.assertIn("Rank F minus", cleaned)
        self.assertIn("100 out of 100", cleaned)

    def test_roman_numerals_preserve_pronoun_i(self):
        raw = "Volume IV: I entered Tier IX while I waited in Part II."
        cleaned = ag.clean_text(raw)
        self.assertIn("I entered", cleaned)
        self.assertIn("while I waited", cleaned)

    def test_system_brackets_and_raw_stage_directions(self):
        raw = "(whispering) [True Name: Lost from Light]."
        cleaned = ag.clean_text(raw)
        self.assertNotIn("whispering", cleaned)
        self.assertIn("True Name: Lost from Light.", cleaned)
        self.assertNotIn(", .", cleaned)

    def test_expressions_and_chunking_preserve_display_text(self):
        paragraphs = [
            "Chapter 12: Silent Blade",
            'Sunny whispered softly, "Stay back behind the shadow."',
            "***",
            'Kai laughed loudly and shouted, "Look at that beast!"',
        ]
        spk = [ag.inject_expressions(p) for p in paragraphs]
        c_spk, c_disp = ag.chunk_text(spk, paragraphs_display=paragraphs, max_words=100)
        self.assertEqual(len(c_spk), 1)
        self.assertEqual(len(c_disp), 1)
        self.assertIn("Chapter 12: Silent Blade", c_spk[0])
        self.assertIn("\n\n", c_spk[0])
        # Original display text must preserve raw novel text without TTS modifications
        self.assertIn('Sunny whispered softly, "Stay back behind the shadow."', c_disp[0])

    def test_sentence_splitting_avoids_abbreviations(self):
        text = "Mr. Sunny waited calmly. Dr. Nephis arrived! Then silence fell."
        sents = ag.split_into_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertEqual(sents[0], "Mr. Sunny waited calmly.")
        self.assertEqual(sents[1], "Dr. Nephis arrived!")
        self.assertEqual(sents[2], "Then silence fell.")


class TestAudioValidationAndMastering(unittest.TestCase):
    def test_validate_audio_bytes_checks_integrity(self):
        self.assertFalse(audio_mastering.validate_audio_bytes(b"<html>error</html>", "wav")[0])
        self.assertFalse(audio_mastering.validate_audio_bytes(_make_silent_wav_bytes(0.5), "wav", word_count=5)[0])
        self.assertFalse(audio_mastering.validate_audio_bytes(_make_sine_wav_bytes(0.2), "wav", word_count=20)[0])
        ok, reason, dur = audio_mastering.validate_audio_bytes(_make_sine_wav_bytes(1.0), "wav", word_count=5)
        self.assertTrue(ok, reason)
        self.assertAlmostEqual(dur, 1.0, places=2)
        self.assertTrue(audio_mastering.validate_audio_bytes(b"OggS" + b"\x00" * 100, "opus")[0])
        self.assertFalse(audio_mastering.validate_audio_bytes(b"NOTOGG" + b"\x00" * 100, "opus")[0])

    def test_create_silence_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "sil.wav")
            d = audio_mastering.create_silence_wav(p, 0.75, sample_rate=48000)
            self.assertAlmostEqual(d, 0.75, places=3)
            measured = audio_utils.get_audio_duration(p)
            self.assertAlmostEqual(measured, 0.75, places=3)

    def test_sentence_subtitles_and_srt_lrc_formatting(self):
        chunks_sents = [
            ["Chapter 1: Dawn"],
            ["First short line.", "Second slightly longer dialogue line!"],
        ]
        timings = [(0.0, 2.0), (2.65, 8.65)]
        subs = audio_mastering.build_sentence_subtitles(chunks_sents, timings)
        self.assertEqual(len(subs), 3)
        self.assertEqual(subs[0]["start"], 0.0)
        self.assertEqual(subs[0]["end"], 2.0)
        self.assertEqual(subs[1]["start"], 2.65)
        self.assertAlmostEqual(subs[2]["end"], 8.65, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            srt_p = os.path.join(tmp, "out.srt")
            lrc_p = os.path.join(tmp, "out.lrc")
            self.assertTrue(audio_utils.generate_srt_from_subtitles(subs, srt_p))
            lrc_txt = audio_utils.generate_lrc_from_subtitles(subs, lrc_p)
            with open(srt_p, "r", encoding="utf-8") as f:
                srt_txt = f.read()
            self.assertIn("00:00:00,000 --> 00:00:02,000", srt_txt)
            self.assertIn("[00:02.65]First short line.", lrc_txt)

    def test_assemble_and_master_mocked_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw0 = os.path.join(tmp, "chunk_000.wav")
            raw1 = os.path.join(tmp, "chunk_001.wav")
            with open(raw0, "wb") as f:
                f.write(_make_sine_wav_bytes(0.8))
            with open(raw1, "wb") as f:
                f.write(_make_sine_wav_bytes(1.2))
            out_opus = os.path.join(tmp, "final.opus")

            def fake_run(cmd, *args, **kwargs):
                res = MagicMock()
                res.returncode = 0
                res.stderr = '{"input_i": "-21.0", "input_tp": "-3.0", "input_lra": "6.0", "input_thresh": "-31.0", "target_offset": "5.0"}'
                # Create expected output file at final arg
                target = cmd[-1]
                if target != "-" and not target.endswith(".txt"):
                    with open(target, "wb") as tf:
                        tf.write(_make_sine_wav_bytes(0.8) if target.endswith(".wav") else b"OggS" + b"\x00" * 1024)
                return res

            with patch("audio_mastering.subprocess.run", side_effect=fake_run):
                timings = audio_mastering.assemble_and_master_chapter(
                    chunk_items=[
                        {"path": raw0, "is_title": True, "scene_break_after": False},
                        {"path": raw1, "is_title": False, "scene_break_after": False},
                    ],
                    cache_dir=tmp,
                    output_path=out_opus,
                    audio_format="opus",
                    bitrate=64,
                    title_pause_sec=0.65,
                )
            self.assertEqual(len(timings), 2)
            self.assertGreater(timings[1][0], timings[0][1])
            self.assertAlmostEqual(timings[1][0] - timings[0][1], 0.65, places=2)
            self.assertTrue(os.path.exists(out_opus))

    def test_call_tts_api_youtube_upload_payload_and_retry(self):
        fake_opus = b"OggS" + b"\x00" * 128
        resp_503 = MagicMock(status_code=503, text='{"message":"overloaded"}')
        resp_503.json.return_value = {"message": "overloaded"}
        resp_200 = MagicMock(status_code=200, content=fake_opus)

        with patch("audiobook_generator.time.sleep", return_value=None), \
             patch("audiobook_generator.requests.post", side_effect=[resp_503, resp_200]) as mock_post:
            out = ag.call_tts_api("test-key", "Hello Sunny", "voice-1", format="opus", bitrate=64)
        self.assertEqual(out, fake_opus)
        self.assertEqual(mock_post.call_count, 2)
        sent_payload = mock_post.call_args_list[0].kwargs["json"]
        self.assertEqual(sent_payload["opus_bitrate"], 64000)
        self.assertEqual(sent_payload["format"], "opus")
        self.assertTrue(sent_payload["normalize"])
        for omitted in ("temperature", "top_p", "chunk_length", "condition_on_previous_chunks", "prosody"):
            self.assertNotIn(omitted, sent_payload)


class TestSchedulerCoverageAndStitching(unittest.TestCase):
    def test_group_chapters_smartly_and_filters(self):
        files = ["Chapter 01_Intro.zip", "Chapter 02_Mid.zip", "Chapter 03_End.zip", "Chapter 10_Skip.zip"]
        batches = gau.group_chapters_smartly(files, base_size=2)
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 3)  # remainder <= 1.5x merged cleanly
        self.assertEqual(len(batches[1]), 1)

        self.assertFalse(gau.is_valid_chapter_file("novelInfo.txt"))
        self.assertFalse(gau.is_valid_chapter_file("Shadow Slave_cover.jpg"))
        self.assertTrue(gau.is_valid_chapter_file("Chapter 81_Awakening.zip"))

    def test_hf_coverage_analysis_for_audio(self):
        records = [
            {"original_name": "Reverend Insanity - Chapters 81-100.opus", "role": "chapter_audio", "series": "Reverend Insanity"},
            {"original_name": "Reverend Insanity - Chapters 101-110.opus", "role": "chapter_audio", "series": "Reverend Insanity"},
        ]
        res = hf_uploader.analyze_chapter_coverage(records, novel_name="Reverend Insanity", target_start=81, target_end=120)
        self.assertFalse(res["is_complete"])
        self.assertEqual(res["missing_spans"], [(111, 120)])
        self.assertEqual(len(res["covered_chapters"]), 30)

    def test_merge_master_timelines_and_subtitles(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "Novel - Chapters 1-2.wav")
            p2 = os.path.join(tmp, "Novel - Chapters 3-4.wav")
            with open(p1, "wb") as f:
                f.write(_make_sine_wav_bytes(10.0))
            with open(p2, "wb") as f:
                f.write(_make_sine_wav_bytes(12.0))

            tl1 = os.path.join(tmp, "Novel - Chapters 1-2_timeline.json")
            tl2 = os.path.join(tmp, "Novel - Chapters 3-4_timeline.json")
            with open(tl1, "w", encoding="utf-8") as f:
                json.dump([{"number": 1, "title": "One", "start": 0.0, "end": 5.0}, {"number": 2, "title": "Two", "start": 5.0, "end": 10.0}], f)
            with open(tl2, "w", encoding="utf-8") as f:
                json.dump([{"number": 3, "title": "Three", "start": 0.0, "end": 12.0}], f)

            sub1 = os.path.join(tmp, "Novel - Chapters 1-2_subtitles.json")
            sub2 = os.path.join(tmp, "Novel - Chapters 3-4_subtitles.json")
            with open(sub1, "w", encoding="utf-8") as f:
                json.dump([{"text": "Ch1 line", "start": 1.0, "end": 2.0, "chapter": 1}], f)
            with open(sub2, "w", encoding="utf-8") as f:
                json.dump([{"text": "Ch3 line", "start": 1.5, "end": 3.5, "chapter": 3}], f)

            ts, m_tl, m_subs = sau.merge_master_timelines_and_subtitles([p1, p2], [tl1, tl2], [sub1, sub2])
            self.assertEqual(len(ts), 3)
            self.assertEqual(m_tl[2]["start"], 10.0)
            self.assertEqual(m_subs[1]["start"], 11.5)
            self.assertEqual(m_subs[1]["end"], 13.5)

    def test_matrix_scheduler_queue_parsing(self):
        state = {"novels": {"Reverend Insanity": {"next_start_episode": 81}, "Shadow Slave": {"next_start_episode": 100}}}
        runners = matrix_scheduler.parse_queue_string("Reverend Insanity:2x20", state)
        self.assertEqual(len(runners), 2)
        self.assertEqual(runners[0]["chapters"], "81-100")
        self.assertEqual(runners[1]["chapters"], "101-120")

    def test_no_hardcoded_secrets_in_repo(self):
        forbidden = ["ghp_", "hf_" + "atYf", "KGAT_", "GOCSPX-", "ns_live_"]
        for root, dirs, files in os.walk(REPO_ROOT):
            dirs[:] = [d for d in dirs if d not in (".git", "__pycache__")]
            for fname in files:
                if fname == "test_audio_pipeline.py":
                    continue
                if fname.endswith((".py", ".yml", ".yaml", ".json", ".ipynb", ".md")):
                    path = os.path.join(root, fname)
                    with open(path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                    for tok in forbidden:
                        self.assertNotIn(tok, content, f"Hardcoded token prefix {tok} found in {path}")


class TestPresentationAndTelegramPolish(unittest.TestCase):
    def test_sanitize_filename_component_and_subtitle_extraction(self):
        self.assertEqual(
            ag.sanitize_filename_component("Chapter 1: A Fictional Story"),
            "Chapter 1 - A Fictional Story",
        )
        self.assertEqual(
            ag.extract_episode_subtitle("Chapter 1: A Fictional Story"),
            "A Fictional Story",
        )
        self.assertEqual(
            ag.extract_episode_subtitle("Volume 1 - Chapter 12: Silent Blade"),
            "Silent Blade",
        )

    def test_wrap_text_lines_avoids_truncation_for_cover_titles(self):
        title = "THE NAMELESS EXTRA I PROOFREAD THIS WORLD"
        lines, fits = ag.wrap_text_lines(title, lambda s: len(s) * 18, max_width=470, max_lines=3)
        self.assertTrue(fits)
        self.assertLessEqual(len(lines), 3)
        self.assertFalse(any(ln.endswith("...") for ln in lines))

        too_long = " ".join(["WORD"] * 20)
        lines2, fits2 = ag.wrap_text_lines(too_long, lambda s: len(s) * 18, max_width=200, max_lines=2)
        self.assertFalse(fits2)
        self.assertEqual(len(lines2), 2)
        self.assertTrue(lines2[-1].endswith("..."))

    def test_tracker_suppresses_manual_badge_and_clears_cancel_button(self):
        with tempfile.TemporaryDirectory() as tmp:
            tracker = telegram_tracker.TelegramTracker()
            tracker.token = "bot-tok"
            tracker.chat_id = "12345"
            tracker._state_file = os.path.join(tmp, "tracker.json")
            tracker._message_id = None

            with patch.object(
                tracker,
                "_api_call",
                return_value={"ok": True, "result": {"message_id": 77}},
            ) as mock_api:
                tracker.start_job("The Nameless Extra", "Chapter 1", runner_id=1, batch_label="Manual")
                start_payload = mock_api.call_args_list[-1].args[1]
                self.assertEqual(start_payload["parse_mode"], "HTML")
                self.assertNotIn("(Manual)", start_payload["text"])
                self.assertLessEqual(len(telegram_tracker.DIVIDER), 16)

                tracker.complete_hf_job("The Nameless Extra", "1", aud_size=8.97)
                done_method, done_payload = mock_api.call_args_list[-1].args
                self.assertEqual(done_method, "editMessageText")
                self.assertEqual(done_payload["reply_markup"], {"inline_keyboard": []})
                self.assertNotIn("(Manual)", done_payload["text"])
                self.assertNotIn("aria2c", done_payload["text"])

    def test_dispatch_hf_sends_single_release_card_with_buttons_and_audio_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio_p = os.path.join(tmp, "The Nameless Extra - Chapter 1 - A Fictional Story.opus")
            cover_p = os.path.join(tmp, "The Nameless Extra - Chapter 1 - A Fictional Story_cover.jpg")
            srt_p = os.path.join(tmp, "The Nameless Extra - Chapter 1 - A Fictional Story_subtitles.srt")
            lrc_p = os.path.join(tmp, "The Nameless Extra - Chapter 1 - A Fictional Story_subtitles.lrc")
            sub_p = os.path.join(tmp, "The Nameless Extra - Chapter 1 - A Fictional Story_subtitles.json")
            for p in (audio_p, cover_p, srt_p, lrc_p, sub_p):
                with open(p, "wb") as f:
                    f.write(b"test")

            fake_hf_res = {
                "audio": {"download_url": "https://dl.example/aud.opus", "direct_url": "https://hf.example/aud", "size_mb": 8.97},
                "cover": {"download_url": "https://dl.example/cov.jpg", "size_mb": 0.35},
                "srt": {"download_url": "https://dl.example/sub.srt"},
                "lrc": {"download_url": "https://dl.example/sub.lrc"},
                "subtitles": {"download_url": "https://dl.example/sub.json", "size_mb": 0.03},
            }

            with patch.dict(os.environ, {"HF_TOKEN": "tok-test"}, clear=False), \
                 patch("hf_uploader.upload_bundle_to_hf", return_value=fake_hf_res), \
                 patch("generate_and_upload.bundle_to_output", return_value=[]), \
                 patch("generate_and_upload.notify_hf_complete") as mock_done, \
                 patch("generate_and_upload.send_telegram_photo", return_value=True) as mock_photo, \
                 patch("generate_and_upload.send_telegram_message", return_value=True) as mock_msg, \
                 patch("generate_and_upload.send_telegram_file", return_value=True) as mock_file:
                ok = gau.dispatch_upload(
                    audio_path=audio_p,
                    title="The Nameless Extra I Proofread This World - Chapter 1: A Fictional Story | Audiobook",
                    cover_path=cover_p,
                    subtitles_path=sub_p,
                    srt_path=srt_p,
                    lrc_path=lrc_p,
                    timestamps_block="00:00 Chapter 1: A Fictional Story",
                    duration_str="16:36",
                    upload_target="hf",
                    series_title="The Nameless Extra I Proofread This World",
                    chapter_range="1",
                    runner_id=1,
                    batch_label="Manual",
                )

            self.assertTrue(ok)
            mock_done.assert_called_once()
            mock_msg.assert_not_called()
            mock_photo.assert_called_once()
            photo_cap = mock_photo.call_args.kwargs["caption"]
            self.assertNotIn("(Manual)", photo_cap)
            self.assertNotIn("aria2c", photo_cap)
            self.assertNotIn("00:00 Chapter 1", photo_cap)
            kb = mock_photo.call_args.kwargs["reply_markup"]["inline_keyboard"]
            self.assertEqual(len(kb), 2)
            self.assertEqual(kb[0][0]["url"], "https://dl.example/aud.opus")
            self.assertEqual(len(kb[1]), 4)

            mock_file.assert_called_once()
            self.assertEqual(mock_file.call_args.kwargs["title"], "Chapter 1: A Fictional Story")
            self.assertEqual(
                mock_file.call_args.kwargs["performer"],
                "The Nameless Extra I Proofread This World · Shyrlo (Shynao)",
            )

    def test_send_audio_bundle_zips_companion_files_and_sets_audio_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            aud_p = os.path.join(tmp, "Series - Ch1.opus")
            cov_p = os.path.join(tmp, "Series - Ch1_cover.jpg")
            srt_p = os.path.join(tmp, "Series - Ch1_subtitles.srt")
            lrc_p = os.path.join(tmp, "Series - Ch1_subtitles.lrc")
            sub_p = os.path.join(tmp, "Series - Ch1_subtitles.json")
            tl_p = os.path.join(tmp, "Series - Ch1_timeline.json")
            for p in (aud_p, cov_p, srt_p, lrc_p, sub_p, tl_p):
                with open(p, "wb") as f:
                    f.write(b"data")

            post_calls = []
            def fake_post(url, data=None, files=None, timeout=None, **kwargs):
                post_calls.append({
                    "url": url,
                    "data": dict(data or {}),
                    "file_names": {k: v[0] for k, v in (files or {}).items()},
                })
                resp = MagicMock()
                resp.status_code = 200
                resp.text = '{"ok":true}'
                resp.json.return_value = {"ok": True}
                return resp

            with patch("telegram_uploader.bundle_to_output", return_value=[]), \
                 patch("telegram_uploader.get_credentials", return_value=("bot", "123")), \
                 patch("telegram_uploader.requests.post", side_effect=fake_post):
                ok = tu.send_audio_bundle(
                    audio_path=aud_p,
                    cover_path=cov_p,
                    subtitles_path=sub_p,
                    srt_path=srt_p,
                    lrc_path=lrc_p,
                    timeline_path=tl_p,
                    title="Chapter 1: A Fictional Story",
                    series_title="The Nameless Extra",
                    chapter_range="1",
                    try_hf_fallback=False,
                    duration_str="16:36",
                )

            self.assertTrue(ok)
            # Photo + sendAudio + single subtitles ZIP = 3 calls instead of 6 separate bubbles
            self.assertEqual(len(post_calls), 3)
            self.assertIn("/sendPhoto", post_calls[0]["url"])
            self.assertIn("/sendAudio", post_calls[1]["url"])
            self.assertEqual(post_calls[1]["data"].get("title"), "Chapter 1: A Fictional Story")
            self.assertEqual(post_calls[1]["data"].get("performer"), "The Nameless Extra")
            self.assertIn("/sendDocument", post_calls[2]["url"])
            self.assertIn("_subtitles_pack.zip", post_calls[2]["file_names"].get("document", ""))


class TestContinuousNarrationAndGDriveStructure(unittest.TestCase):
    def test_youtube_upload_chunk_text_preserves_paragraph_newlines(self):
        paragraphs = [
            "Chapter 1: Continuous Flow",
            " ".join(["word"] * 45) + ".",
            " ".join(["more"] * 55) + ".",
            "Next chunk paragraph starts cleanly.",
        ]
        c_spk, c_disp = ag.chunk_text(paragraphs, paragraphs_display=paragraphs, max_words=100)
        self.assertEqual(len(c_spk), 2)
        self.assertIn("\n\n", c_spk[0])
        self.assertIn("\n\nNext chunk paragraph starts cleanly.", c_spk[1])
        self.assertEqual(len(c_disp), 2)

    def test_rms_chunk_balancing_and_smooth_crossfade_joining(self):
        with tempfile.TemporaryDirectory() as tmp:
            quiet_wav = os.path.join(tmp, "quiet.wav")
            loud_wav = os.path.join(tmp, "loud.wav")
            out_wav = os.path.join(tmp, "joined.wav")
            with open(quiet_wav, "wb") as f:
                f.write(_make_sine_wav_bytes(0.5, freq=220.0, amp=2000))
            with open(loud_wav, "wb") as f:
                f.write(_make_sine_wav_bytes(0.5, freq=220.0, amp=12000))

            audio_mastering.balance_wav_chunks_rms([quiet_wav, loud_wav], is_title_flags=[False, False], max_shift_db=10.0)
            q_db = audio_mastering.measure_wav_speech_rms_db(quiet_wav)
            l_db = audio_mastering.measure_wav_speech_rms_db(loud_wav)
            self.assertIsNotNone(q_db)
            self.assertIsNotNone(l_db)
            self.assertLess(abs(q_db - l_db), 1.5)

            bridge_wav = os.path.join(tmp, "bridge.wav")
            audio_mastering.create_comfort_noise_wav(bridge_wav, 0.14, sample_rate=48000)
            b_dur = audio_utils.get_audio_duration(bridge_wav)
            self.assertAlmostEqual(b_dur, 0.14, places=3)

            timings = audio_mastering.join_wav_segments_smoothly(
                [
                    {"path": quiet_wav, "key": 0, "crossfade_ms": 0.0},
                    {"path": bridge_wav, "key": None, "crossfade_ms": 14.0},
                    {"path": loud_wav, "key": 1, "crossfade_ms": 14.0},
                ],
                out_wav,
                sample_rate=48000,
                channels=1,
            )
            self.assertIn(0, timings)
            self.assertIn(1, timings)
            self.assertAlmostEqual(timings[0][0], 0.0, places=3)
            self.assertGreater(timings[1][0], timings[0][1])

    def test_structured_gdrive_discovery_and_extensionless_chapters(self):
        import extract_novel_chapters as enc
        import novel_info_manager as nim

        root_items = {
            "items": [
                {"id": "dir_audio", "name": "Audio", "type": "folder"},
                {"id": "dir_chapters", "name": "Chapters", "type": "folder"},
                {"id": "dir_meta", "name": "Metadata", "type": "folder"},
            ]
        }
        meta_items = {
            "items": [
                {"id": "f_cov", "name": "cover.jpg", "download": "https://gd/cov", "size": 1000},
                {"id": "f_bg", "name": "thumb_bg.png", "download": "https://gd/bg", "size": 2000},
                {"id": "f_info", "name": "novelInfo.txt", "download": "https://gd/info", "size": 100},
                {"id": "f_font", "name": "Shadow Slave.otf", "download": "https://gd/font", "size": 39448},
            ]
        }
        chap_items = {
            "items": [
                {"id": "ch_noext", "name": "Chapter 3245 - God Heart", "mimeType": "text/plain", "download": "https://gd/3245"},
                {"id": "ch_esc", "name": "Chapter 589 - #U201cSowing Discord#U201d.txt", "mimeType": "text/plain", "download": "https://gd/589"},
            ]
        }
        aud_items = {
            "items": [
                {"id": "sub_019", "name": "019 - Shadow Slave - Chapters 1131-1200 | Full Audiobook", "mimeType": None, "size": None},
            ]
        }
        sub019_items = {
            "items": [
                {"id": "mp3_019", "name": "019 - Shadow Slave - Chapters 1131-1200.mp3", "size": 284000000, "download": "https://gd/mp3"},
                {"id": "epub_019", "name": "019 - Shadow Slave - Chapters 1131-1200.epub", "size": 163000, "download": "https://gd/epub"},
            ]
        }

        def fake_fetch(fid, timeout=15):
            s = str(fid)
            if "dir_meta" in s:
                return meta_items
            if "dir_chapters" in s:
                return chap_items
            if "dir_audio" in s:
                return aud_items
            if "sub_019" in s:
                return sub019_items
            return root_items

        with patch.object(enc, "_fetch_gdrive_folder_json", side_effect=fake_fetch):
            disc = enc.discover_remote_novel_contents("root_ss", download_archives=False, include_audio_tree=True)

        self.assertEqual(disc["structure"], "structured")
        self.assertIn(3245, disc["chapters"])
        self.assertIn(589, disc["chapters"])
        self.assertEqual(disc["cover_item"]["name"], "cover.jpg")
        self.assertEqual(disc["thumb_bg_item"]["name"], "thumb_bg.png")
        self.assertEqual(len(disc["font_items"]), 1)
        self.assertEqual(len(disc["audio_items"]), 1)
        self.assertEqual(disc["audio_items"][0]["audio_item"]["name"], "019 - Shadow Slave - Chapters 1131-1200.mp3")

        # LOTM fallback should never default author to Guiltythree
        with patch.object(nim, "fetch_remote_novel_info", return_value={}):
            lotm_info = nim.get_novel_info("Lord of the Mysteries")
        self.assertEqual(lotm_info["author"], "Cuttlefish That Loves Diving")

    def test_custom_font_resolution_and_cover_generation(self):
        import cover_generator as cg

        with tempfile.TemporaryDirectory() as tmp:
            fonts_dir = os.path.join(tmp, "fonts")
            os.makedirs(fonts_dir)
            fake_font = os.path.join(fonts_dir, "Lord of The Mysteries.otf")
            with open(fake_font, "wb") as f:
                f.write(b"\x00" * 2048)

            resolved = cg.resolve_novel_font_path("Lord of the Mysteries", fonts_dir=fonts_dir, novel_dir=tmp)
            self.assertEqual(resolved, os.path.abspath(fake_font))

        try:
            import PIL  # noqa: F401
            has_pil = True
        except ImportError:
            has_pil = False

        if has_pil:
            with tempfile.TemporaryDirectory() as tmp:
                thumb_out = os.path.join(tmp, "test_thumb.webp")
                cov_out = os.path.join(tmp, "cover.webp")
                pos_out = os.path.join(tmp, "poster.webp")
                self.assertTrue(cg.generate_chapter_thumbnail("Lord of the Mysteries", "Chapters 1-23", "1-23", "Cuttlefish That Loves Diving", thumb_out))
                self.assertTrue(cg.generate_series_cover("Lord of the Mysteries", cov_out))
                self.assertTrue(cg.generate_series_poster("Lord of the Mysteries", pos_out))
                with open(cov_out, "rb") as f:
                    self.assertEqual(f.read(4), b"RIFF")


class TestOptimizationReconstructionAndSync(unittest.TestCase):
    def test_silencedetect_alignment_and_lotm_anomaly_isolation(self):
        import reconstruct_audiobooks as ra

        stderr_sample = (
            "[silencedetect @ 0x1] silence_start: 120.5\n"
            "[silencedetect @ 0x1] silence_end: 122.0 | silence_duration: 1.5\n"
            "[silencedetect @ 0x1] silence_start: 300.0\n"
            "[silencedetect @ 0x1] silence_end: 318.0 | silence_duration: 18.0\n"
        )
        silences = ra.parse_silencedetect_output(stderr_sample)
        self.assertEqual(len(silences), 2)
        self.assertEqual(silences[1]["duration"], 18.0)

        ch1_txt = " ".join(f"klein crimson moon backlund tarot clocktower token{i}" for i in range(45))
        ch2_txt = " ".join(f"roselle diary grey fog sefirah castle nighthawks sigil{i}" for i in range(45))
        ch4_txt = " ".join(f"dunn smith beyonders evernight church sequence nine artifact{i}" for i in range(45))
        chapters = {
            1: {"number": 1, "title": "Chapter 1: Crimson", "sentences_display": [ch1_txt], "tokens": ra._norm_tokens(ch1_txt)},
            2: {"number": 2, "title": "Chapter 2: Situation", "sentences_display": [ch2_txt], "tokens": ra._norm_tokens(ch2_txt)},
            4: {"number": 4, "title": "Chapter 4: Divination", "sentences_display": [ch4_txt], "tokens": ra._norm_tokens(ch4_txt)},
        }
        idx = ra.build_chapter_ngram_index(chapters, n=4)

        w_segs = [
            {"start": 0.0, "end": 45.0, "text": ch1_txt},
            # Duplicate replay of chapter 1
            {"start": 50.0, "end": 95.0, "text": ch1_txt},
            # Ambiguous unaligned speech that should be preserved & flagged for review (not deleted!)
            {"start": 100.0, "end": 122.0, "text": " ".join(f"klein maybe partial unclear words{i}" for i in range(30))},
            # Jumps straight to chapter 4 (skipping chapter 3!)
            {"start": 318.0, "end": 370.0, "text": ch4_txt},
        ]
        audit = ra.align_and_audit_segments(
            whisper_segments=w_segs,
            chapters=chapters,
            ngram_index=idx,
            silences=silences,
            hint_range=(1, 4),
            total_duration=400.0,
            silence_trim_threshold_sec=6.0,
        )
        # Silence >= 6s (300..318 -> inner 300.6..317.4) & duplicate ch1 (50..95) marked for exclusion
        reasons = [s["reason"] for s in audit["excluded_spans"]]
        self.assertIn("confirmed_dead_silence", reasons)
        self.assertIn("confirmed_duplicate_section", reasons)
        # Ambiguous section preserved & flagged rather than deleted
        self.assertTrue(audit["needs_manual_review"])
        self.assertNotIn("confirmed_unmatched_corrupt_audio", reasons)
        # Skipped chapters 2 and 3 documented
        self.assertIn(3, audit["skipped_chapters"])

        keeps = ra.compute_keep_intervals(400.0, audit["excluded_spans"])
        self.assertGreaterEqual(len(keeps), 3)
        remapped = ra._remap_time_after_exclusions(370.0, keeps, crossfade_sec=0.025)
        self.assertLess(remapped, 370.0)

    def test_novels_stream_sync_client_polling_and_webp_magic(self):
        import trigger_novels_stream_sync as sync_cli
        import optimize_hf_images as ohi

        self.assertTrue(ohi.is_webp_bytes(b"RIFF\x00\x00\x00\x00WEBPVP8 "))
        self.assertFalse(ohi.is_webp_bytes(b"\xff\xd8\xff\xe0JFIF"))
        self.assertIn("name=cover.webp", ohi.re_replace_url_name("https://dl.example/?repo=a&name=cover.jpg", "cover.webp"))

        responses = [
            {"ok": True, "novels": [{"id": "shadow-slave"}, {"id": "lord-of-the-mysteries"}]},
            {"ok": True, "accepted": True, "jobId": "job_abc", "statusUrl": "/api/ext/sync/job_abc"},
            {"ok": True, "job": {"id": "job_abc", "status": "running", "processedNovels": 1, "totalNovels": 2}},
            {"ok": True, "job": {"id": "job_abc", "status": "completed", "processedNovels": 2, "totalNovels": 2}},
        ]
        with patch.object(sync_cli, "_api_request", side_effect=responses) as mock_req, \
             patch("trigger_novels_stream_sync.time.sleep", return_value=None):
            res = sync_cli.trigger_and_wait_sync(
                api_key="test-key",
                novel_ids=["shadow-slave", "lord-of-the-mysteries"],
                poll_interval_sec=0.01,
            )
        self.assertEqual(res["job"]["status"], "completed")
        self.assertEqual(mock_req.call_count, 4)

        with patch.object(sync_cli, "trigger_and_wait_sync", side_effect=lambda **kw: {"ok": True, "novelIds": kw["novel_ids"], "job": {"status": "completed"}}) as mock_single:
            per_res = sync_cli.sync_novels_individually(
                api_key="test-key",
                novel_ids=["shadow-slave", "lord-of-the-mysteries"],
            )
        self.assertEqual(len(per_res), 2)
        self.assertEqual(mock_single.call_count, 2)

        # Verify HTTP 308 Permanent Redirect preserves POST method, JSON payload, and Authorization header
        seen_urls = []
        class _RedirectResp:
            def __init__(self, body):
                self._body = body
            def read(self):
                return self._body
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_urlopen_308(req, timeout=0):
            seen_urls.append((req.full_url, req.get_method(), req.get_header("Authorization"), req.data))
            if len(seen_urls) == 1:
                raise sync_cli.urllib.error.HTTPError(
                    req.full_url, 308, "Permanent Redirect",
                    {"Location": "https://novelstream.site/api/ext/sync"}, None,
                )
            return _RedirectResp(b'{"ok": true, "accepted": true}')

        with patch.object(sync_cli.urllib.request, "urlopen", side_effect=fake_urlopen_308):
            out_308 = sync_cli._api_request(
                "https://novels-stream.e-ux.workers.dev/api/ext/sync",
                "secret-k",
                method="POST",
                payload={"novelIds": ["shadow-slave"]},
            )
        self.assertTrue(out_308["ok"])
        self.assertEqual(seen_urls[1][0], "https://novelstream.site/api/ext/sync")
        self.assertEqual(seen_urls[1][1], "POST")
        self.assertEqual(seen_urls[1][2], "Bearer secret-k")
        self.assertIsNotNone(seen_urls[1][3])

    def test_upload_series_covers_to_hf_updates_indexes(self):
        import hf_uploader as hfu

        mock_api = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            cov = os.path.join(tmp, "cover.webp")
            pos = os.path.join(tmp, "poster.webp")
            with open(cov, "wb") as f:
                f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
            with open(pos, "wb") as f:
                f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")

            with patch.object(hfu, "HfApi", return_value=mock_api), \
                 patch.object(hfu, "_update_remote_indexes") as mock_upd:
                res = hfu.upload_series_covers_to_hf(
                    series_title="Lord of the Mysteries",
                    cover_path=cov,
                    poster_path=pos,
                    token="hf_test_token",
                    repo_id="ausable14/DB",
                )

        self.assertEqual(set(res.keys()), {"series_cover", "series_poster"})
        self.assertEqual(mock_api.upload_file.call_count, 2)
        mock_upd.assert_called_once()
        updated_records = mock_upd.call_args[0][5]
        self.assertEqual(len(updated_records), 2)

    def test_transcribe_audio_cached_predecodes_with_ffmpeg_bypassing_pyav(self):
        import types
        import reconstruct_audiobooks as ra

        captured = {}

        class FakeSeg:
            start = 0.0
            end = 1.5
            text = "Crimson moon rose above Backlund."

        class FakeWhisperModel:
            def __init__(self, *args, **kwargs):
                captured["init_kwargs"] = kwargs

            def transcribe(self, inp, **kwargs):
                captured["input"] = inp
                return [FakeSeg()], {}

        class _FakeFloatArr:
            def __truediv__(self, s):
                return ["fake_pcm_array"]

        class _FakeIntArr:
            def astype(self, dt):
                return _FakeFloatArr()

        fake_fw = types.SimpleNamespace(WhisperModel=FakeWhisperModel)
        fake_np = types.SimpleNamespace(
            int16="int16",
            float32="float32",
            fromfile=lambda path, dtype=None: _FakeIntArr(),
        )

        with tempfile.TemporaryDirectory() as tmp:
            audio_p = os.path.join(tmp, "sample.mp3")
            cache_p = os.path.join(tmp, "sample.whisper.json")
            with open(audio_p, "wb") as f:
                f.write(b"fake")

            def fake_subproc(cmd, **kw):
                pcm_out = cmd[-1]
                with open(pcm_out, "wb") as pf:
                    pf.write(b"\x01\x00\x02\x00")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.dict(sys.modules, {"faster_whisper": fake_fw, "numpy": fake_np}), \
                 patch.object(ra.subprocess, "run", side_effect=fake_subproc):
                segs = ra.transcribe_audio_cached(audio_p, cache_p, model_size="tiny.en")

            self.assertEqual(len(segs), 1)
            self.assertEqual(captured["input"], ["fake_pcm_array"])
            self.assertTrue(os.path.exists(cache_p))

            # Also verify streaming multi-chunk mode when total_bytes > chunk_bytes
            chunk_cache_p = os.path.join(tmp, "chunked.whisper.json")
            chunk_inputs = []

            class FakeChunkWhisperModel:
                def __init__(self, *args, **kwargs):
                    pass

                def transcribe(self, inp, **kwargs):
                    chunk_inputs.append(inp)
                    return [FakeSeg()], {}

            fake_fw2 = types.SimpleNamespace(WhisperModel=FakeChunkWhisperModel)
            fake_np2 = types.SimpleNamespace(
                int16="int16",
                float32="float32",
                fromfile=lambda path, dtype=None: _FakeIntArr(),
                frombuffer=lambda buf, dtype=None: _FakeIntArr(),
            )

            def fake_subproc_large(cmd, **kw):
                pcm_out = cmd[-1]
                # 64,000 bytes == 32,000 samples == 2.0 sec -> 2 chunks of 1.0 sec (32,000 bytes each)
                with open(pcm_out, "wb") as pf:
                    pf.write(b"\x01\x00" * 32000)
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.dict(sys.modules, {"faster_whisper": fake_fw2, "numpy": fake_np2}), \
                 patch.object(ra.subprocess, "run", side_effect=fake_subproc_large):
                c_segs = ra.transcribe_audio_cached(audio_p, chunk_cache_p, model_size="tiny.en", chunk_sec=1.0)

            self.assertEqual(len(chunk_inputs), 2)
            self.assertEqual(len(c_segs), 2)
            self.assertEqual(c_segs[0]["start"], 0.0)
            self.assertEqual(c_segs[1]["start"], 1.0)
            self.assertEqual(c_segs[1]["end"], 2.5)

    def test_reconstruct_novel_end_to_end_pipeline(self):
        import shutil
        import subprocess as sp
        import reconstruct_audiobooks as ra

        ch1_txt = " ".join(f"klein crimson moon backlund tarot clocktower token{i}" for i in range(45))
        fake_chapters = {
            1: {
                "number": 1,
                "title": "Chapter 1: Crimson",
                "sentences_display": [ch1_txt],
                "tokens": ra._norm_tokens(ch1_txt),
                "opening_tokens": ra._norm_tokens(ch1_txt)[:24],
            }
        }
        fake_discovered = {
            "audio_items": [{
                "audio_item": {
                    "id": "aud1",
                    "name": "001 - Lord of the Mysteries Chapter 1-1 - Immersive audiobook experience.mp3",
                    "size": 0,
                    "download": "https://dl.example/001.mp3",
                }
            }]
        }

        with tempfile.TemporaryDirectory() as tmp:
            src_mp3 = os.path.join(tmp, "source_sample.mp3")
            has_ffmpeg = bool(shutil.which("ffmpeg"))
            if has_ffmpeg:
                sp.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=2.5",
                    "-c:a", "libmp3lame", "-b:a", "64k", src_mp3,
                ], check=True)
            else:
                with open(src_mp3, "wb") as f:
                    f.write(b"\xff\xfb\x90\x00" * 512)

            records_out = os.path.join(tmp, "records.json")
            audit_out = os.path.join(tmp, "audit.json")

            def fake_dl(url, dest_path, expected_size=None, retries=4):
                shutil.copy2(src_mp3, dest_path)

            fake_w_segs = [{"start": 0.1, "end": 2.4, "text": ch1_txt}]

            def fake_reencode(s_mp3, keeps, out_opus, **kw):
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" * 512)
                return True

            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "transcribe_audio_cached", return_value=fake_w_segs), \
                 patch.object(ra, "upload_bundle_to_hf", return_value={"all": [{"id": "rec1", "role": "chapter_audio", "path": "Lord of the Mysteries/x.dat"}]}) as mock_up:
                if has_ffmpeg:
                    rep = ra.reconstruct_novel(
                        novel_name="Lord of the Mysteries",
                        parts_filter="1",
                        upload_hf=True,
                        defer_index=True,
                        work_dir=tmp,
                        records_out_path=records_out,
                        audit_out_path=audit_out,
                        silence_threshold_sec=6.0,
                    )
                else:
                    with patch.object(ra, "get_audio_duration", return_value=2.5), \
                         patch.object(ra, "detect_audio_silences", return_value=[]), \
                         patch.object(ra, "detect_whisper_silence_gaps", return_value=([], [])), \
                         patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                         patch.object(ra, "generate_chapter_thumbnail", side_effect=lambda **kw: open(kw["output_path"], "wb").write(b"RIFF\x00\x00\x00\x00WEBPVP8 ") or True), \
                         patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                         patch.object(ra, "embed_cover_in_audio", return_value=True):
                        rep = ra.reconstruct_novel(
                            novel_name="Lord of the Mysteries",
                            parts_filter="1",
                            upload_hf=True,
                            defer_index=True,
                            work_dir=tmp,
                            records_out_path=records_out,
                            audit_out_path=audit_out,
                            silence_threshold_sec=6.0,
                        )
                self.assertEqual(len(rep["processed_parts"]), 1)
                self.assertEqual(rep["processed_parts"][0]["aligned_range"], "1")
                mock_up.assert_called_once()
                self.assertTrue(os.path.exists(records_out))
                self.assertTrue(os.path.exists(audit_out))
                self.assertTrue(os.path.exists(os.path.join(tmp, "audit.md")))

    def test_hf_backoff_and_batched_bundle_commit(self):
        import hf_uploader as hfu

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("429 Too Many Requests")
            return "ok"

        with patch("hf_uploader.time.sleep", return_value=None):
            res = hfu._hf_call_with_backoff(flaky, max_retries=4, base_delay=0.01, label="test")
        self.assertEqual(res, "ok")
        self.assertEqual(calls["n"], 3)

        mock_api = MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            aud = os.path.join(tmp, "a.opus")
            cov = os.path.join(tmp, "a_cover.webp")
            srt = os.path.join(tmp, "a_subtitles.srt")
            for p in (aud, cov, srt):
                with open(p, "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
            fake_op = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
                path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj
            )
            with patch.object(hfu, "HfApi", return_value=mock_api), \
                 patch.object(hfu, "CommitOperationAdd", side_effect=fake_op), \
                 patch.object(hfu, "_update_remote_indexes") as mock_upd:
                out = hfu.upload_bundle_to_hf(
                    audio_path=aud,
                    cover_path=cov,
                    srt_path=srt,
                    path_in_repo="Lord of the Mysteries",
                    series_title="Lord of the Mysteries",
                    chapter_range="1-23",
                    repo_id="ausable14/DB",
                    token="hf_test_token",
                    defer_index=True,
                )
        # All bundle files committed atomically in ONE create_commit rather than N upload_file calls
        mock_api.create_commit.assert_called_once()
        mock_api.upload_file.assert_not_called()
        mock_upd.assert_not_called()
        self.assertEqual(len(out["all"]), 3)

    def test_lotm_alignment_ignores_stray_outlier_window_matches(self):
        import reconstruct_audiobooks as ra

        c1 = " ".join(f"klein tingen grey fog nighthawk crimson{i}" for i in range(45))
        c23 = " ".join(f"old neil divination potion pathway beyonder{i}" for i in range(45))
        # Distant chapter 97 shares one short noisy token overlap
        c97 = " ".join(f"backlund duke palace feast conspiracy{i}" for i in range(45))
        chapters = {
            1: {"number": 1, "title": "Chapter 1: Crimson", "sentences_display": [c1], "tokens": ra._norm_tokens(c1)},
            23: {"number": 23, "title": "Chapter 23: Beyonder", "sentences_display": [c23], "tokens": ra._norm_tokens(c23)},
            97: {"number": 97, "title": "Chapter 97: Feast", "sentences_display": [c97], "tokens": ra._norm_tokens(c97)},
        }
        idx = ra.build_chapter_ngram_index(chapters, n=4)
        outlier_words = " ".join(f"backlund duke palace feast conspiracy{i}" for i in range(6)) + " unrelated filler noise words"
        w_segs = [
            {"start": 0.0, "end": 180.0, "text": c1},
            {"start": 185.0, "end": 360.0, "text": c23},
            {"start": 361.0, "end": 376.0, "text": outlier_words},
        ]
        audit = ra.align_and_audit_segments(
            whisper_segments=w_segs,
            chapters=chapters,
            ngram_index=idx,
            hint_range=(1, 23),
            total_duration=380.0,
        )
        run_chs = [r["chapter"] for r in audit["chapter_runs"]]
        self.assertNotIn(97, run_chs)
        self.assertEqual(max(run_chs), 23)

    def test_cover_typography_runs_and_thumb_metadata_parser(self):
        import cover_generator as cg

        meta1 = cg._parse_chapter_thumb_metadata(
            "Shadow Slave",
            "Shadow Slave - Chapter 3236_ Toto Were Not in the Shadow Realm Anymore_cover.webp",
            [],
        )
        self.assertEqual(meta1["chapter_number"], "3236")
        self.assertEqual(meta1["chapter_title"], "Chapter 3236: Toto Were Not in the Shadow Realm Anymore")
        self.assertEqual(meta1["target_name"], "Shadow Slave - Chapter 3236_ Toto Were Not in the Shadow Realm Anymore_cover.webp")

        meta2 = cg._parse_chapter_thumb_metadata("Reverend Insanity", "Reverend Insanity - Chapters 2316-2334_Part2_cover.webp", [])
        self.assertEqual(meta2["chapter_number"], "2316-2334")
        self.assertEqual(meta2["part_num"], 2)

        class FakeFont:
            def __init__(self, bad=()):
                self.bad = set(bad)
            def getmask(self, ch):
                sz = (0, 0) if ch in self.bad else (10, 12)
                return types.SimpleNamespace(size=sz)

        # Full ASCII phrase remains ONE contiguous run to preserve OpenType kerning
        runs = cg._split_font_runs("THE NAMELESS EXTRA", FakeFont(), FakeFont())
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0][0], "THE NAMELESS EXTRA")

    def test_refresh_hf_reuses_existing_cover_ids_and_defaults_no_delete(self):
        import inspect
        import cover_generator as cg

        sig = inspect.signature(cg.refresh_hf_series_assets_and_thumbnails)
        self.assertIs(sig.parameters["delete_superseded"].default, False)

        # Simulate existing DB entries with fixed IDs
        import tempfile, json
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "db.json")
            existing_db = [
                {"id": "deadbeef11112222", "role": "series_poster", "original_name": "poster.webp", "path": "Test Novel/deadbeef11112222.dat"},
                {"id": "cafe333344445555", "role": "series_cover", "original_name": "cover.webp", "path": "Test Novel/cafe333344445555.dat"},
                {"id": "babe666677778888", "role": "cover", "original_name": "Test Novel - Chapter 1_cover.webp", "path": "Test Novel/babe666677778888.dat"},
            ]
            with open(db_path, "w", encoding="utf-8") as f:
                json.dump(existing_db, f)

            committed = []
            def _fake_commit(api, repo_id, repo_type, ops, msg):
                committed.append(ops)
                return types.SimpleNamespace(oid="mockoid")

            def _fake_img(path_out):
                Image.new("RGB", (64, 64), (10, 20, 30)).save(path_out, format="WEBP")
                return True

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = lambda token=None: object()
            fake_hf.hf_hub_download = lambda **kw: db_path
            fake_hf.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
                path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj
            )
            fake_hf.CommitOperationDelete = lambda path_in_repo: types.SimpleNamespace(
                path_in_repo=path_in_repo
            )

            with patch.dict("os.environ", {"HF_TOKEN": "hf_dummy"}), \
                 patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                 patch("hf_uploader._hf_commit_operations", side_effect=_fake_commit), \
                 patch.object(cg, "generate_series_cover", side_effect=lambda t, p: _fake_img(p)), \
                 patch.object(cg, "generate_series_poster", side_effect=lambda t, p: _fake_img(p)), \
                 patch.object(cg, "generate_chapter_thumbnail", side_effect=lambda **kw: _fake_img(kw["output_path"])):
                res = cg.refresh_hf_series_assets_and_thumbnails("Test Novel", token="hf_dummy", out_dir=tmp)

            self.assertEqual(res["deleted_superseded"], 0)
            self.assertEqual(res["refreshed_thumbnails"], 1)
            paths = {op.path_in_repo for op in committed[0]}
            self.assertIn("Test Novel/deadbeef11112222.dat", paths)
            self.assertIn("Test Novel/cafe333344445555.dat", paths)
            self.assertIn("Test Novel/babe666677778888.dat", paths)

    def test_lotm_whisper_gap_flicker_and_duplicate_guards(self):
        import reconstruct_audiobooks as ra

        # 1. Whisper no-speech gaps: quiet room-tone (-42 dB) becomes dead silence, loud >=20s gap becomes review flag
        segs = [
            {"start": 0.0, "end": 10.0, "text": "alpha"},
            {"start": 40.0, "end": 55.0, "text": "beta"},
            {"start": 85.0, "end": 100.0, "text": "gamma"},
        ]

        def fake_vol(path, st, dur):
            if 9.0 <= st <= 11.0:
                return (-42.5, -34.0)
            return (-21.0, -14.0)

        with patch.object(ra, "_measure_span_volume_db", side_effect=fake_vol):
            dead, non_sp = ra.detect_whisper_silence_gaps("dummy.mp3", segs, total_duration=100.0, min_gap_sec=6.0)
        self.assertEqual(len(dead), 1)
        self.assertEqual(dead[0]["duration"], 30.0)
        self.assertEqual(len(non_sp), 1)
        self.assertEqual(non_sp[0]["duration"], 30.0)

        # 2. Local single-window blip Ch 43 -> Ch 74 -> Ch 44 & short <45s repeat preservation
        ch43 = " ".join(f"dunn smith nighthawk blackthorn tingen clue{i}" for i in range(45))
        ch44 = " ".join(f"old neil ritual mysticism potion formula{i}" for i in range(45))
        ch74 = " ".join(f"qilangos hurricane creeping hunger voyage sea{i}" for i in range(45))
        chapters = {
            43: {"number": 43, "title": "Ch 43", "sentences_display": [ch43], "tokens": ra._norm_tokens(ch43)},
            44: {"number": 44, "title": "Ch 44", "sentences_display": [ch44], "tokens": ra._norm_tokens(ch44)},
            74: {"number": 74, "title": "Ch 74", "sentences_display": [ch74], "tokens": ra._norm_tokens(ch74)},
        }
        idx = ra.build_chapter_ngram_index(chapters, n=4)
        w_segs = [
            {"start": 0.0, "end": 55.0, "text": ch43},
            {"start": 56.0, "end": 72.0, "text": ch74},  # 16s local blip inside hint range 24-75
            {"start": 73.0, "end": 135.0, "text": ch44},
            {"start": 140.0, "end": 158.0, "text": ch44},  # 18s repeat -> preserved, not auto-cut
        ]
        audit = ra.align_and_audit_segments(
            whisper_segments=w_segs,
            chapters=chapters,
            ngram_index=idx,
            silences=dead,
            hint_range=(24, 73),
            total_duration=160.0,
            non_speech_gaps=non_sp,
        )
        run_chs = [r["chapter"] for r in audit["chapter_runs"]]
        self.assertEqual(run_chs, [43, 44])
        self.assertFalse(any(a.get("type") == "out_of_order_chapter" for a in audit["anomalies"]))
        self.assertFalse(any(s.get("reason") == "confirmed_duplicate_section" for s in audit["excluded_spans"]))
        self.assertTrue(any(s.get("reason") == "confirmed_dead_silence" for s in audit["excluded_spans"]))
        self.assertTrue(any(a.get("type") == "non_speech_audio_gap" for a in audit["anomalies"]))

    def test_trigger_kaggle_reconstruct_gpu_notebook_generation(self):
        import json as _json
        import tempfile as _tmp
        import trigger_kaggle as tk

        with _tmp.TemporaryDirectory() as tmp:
            out_dir = os.path.join(tmp, "out")
            calls = []

            def fake_sub(cmd, **kw):
                calls.append(cmd)
                if len(cmd) >= 3 and cmd[:3] == ["kaggle", "kernels", "push"]:
                    push_dir = cmd[4]
                    nb_path = os.path.join(push_dir, "audio-reconstruct-pipeline-r2.ipynb")
                    meta_path = os.path.join(push_dir, "kernel-metadata.json")
                    self.assertTrue(os.path.exists(nb_path))
                    self.assertTrue(os.path.exists(meta_path))
                    nb = _json.load(open(nb_path, "r", encoding="utf-8"))
                    meta = _json.load(open(meta_path, "r", encoding="utf-8"))
                    self.assertTrue(meta["enable_gpu"])
                    self.assertEqual(meta["id"], "mlitus/audio-reconstruct-pipeline-r2")
                    self.assertEqual(nb["metadata"]["kaggle"]["accelerator"], "nvidiaTeslaT4")
                    all_src = "\n".join("".join(c["source"]) for c in nb["cells"])
                    self.assertIn("/tmp/engine", all_src)
                    self.assertIn("--work-dir', '/tmp/reconstruct_work'", all_src)
                    self.assertIn("/kaggle/working/records_ss-35-50.json", all_src)
                    self.assertIn("--defer-index", all_src)
                    return types.SimpleNamespace(returncode=0, stdout="Kernel version 1 successfully pushed. https://www.kaggle.com/code/mlitus/audio-reconstruct-pipeline-r2", stderr="")
                if len(cmd) >= 3 and cmd[:3] == ["kaggle", "kernels", "status"]:
                    return types.SimpleNamespace(returncode=0, stdout="KernelWorkerStatus.COMPLETE", stderr="")
                if len(cmd) >= 3 and cmd[:3] == ["kaggle", "kernels", "output"]:
                    return types.SimpleNamespace(returncode=0, stdout="Output files downloaded", stderr="")
                return types.SimpleNamespace(returncode=0, stdout="", stderr="")

            with patch.dict(os.environ, {"KAGGLE_API_TOKEN": "KGAT_dummy", "KAGGLE_USERNAME": "mlitus", "HF_TOKEN": "hf_dummy"}), \
                 patch.object(tk.tempfile, "gettempdir", return_value=tmp), \
                 patch.object(tk.time, "sleep", return_value=None), \
                 patch.object(tk.subprocess, "run", side_effect=fake_sub), \
                 patch.object(sys, "argv", [
                     "trigger_kaggle.py", "--mode", "reconstruct", "--gpu", "--wait",
                     "--runner-id", "2", "--novel", "Shadow Slave", "--parts", "35-50",
                     "--slug", "ss-35-50", "--defer-index", "--output-dir", out_dir,
                 ]):
                tk.main()

            self.assertTrue(any(c[:3] == ["kaggle", "kernels", "output"] for c in calls))

    def test_merge_collected_records_preserves_existing_series_cover_ids(self):
        import json as _json
        import tempfile as _tmp
        import reconstruct_audiobooks as ra

        with _tmp.TemporaryDirectory() as tmp:
            rec_path = os.path.join(tmp, "records_ss-19-34.json")
            with open(rec_path, "w", encoding="utf-8") as f:
                _json.dump({"novel": "Shadow Slave", "records": [{"id": "abc", "role": "chapter_audio"}]}, f)

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = lambda token=None: object()
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                 patch.object(ra, "_update_remote_indexes") as mock_upd, \
                 patch.object(ra, "fetch_hf_db_records", return_value=[{"role": "series_cover"}, {"role": "series_poster"}]), \
                 patch.object(ra, "generate_series_assets_bundle") as mock_cov:
                out = ra.merge_collected_records(tmp, target_novel="Shadow Slave")
            self.assertEqual(out, {"Shadow Slave": 1})
            mock_upd.assert_called_once()
            mock_cov.assert_not_called()

    def test_fetch_gdrive_folder_json_retries_on_transient_timeout(self):
        import extract_novel_chapters as enc
        import io as _io

        attempts = {"n": 0}
        payload = json.dumps({"items": [{"id": "027", "name": "Part 027"}]}).encode("utf-8")

        class _FakeResp:
            def __init__(self, body):
                self._buf = _io.BytesIO(body)
            def read(self):
                return self._buf.read()
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=0):
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise TimeoutError("The handshake operation timed out")
            return _FakeResp(payload)

        with patch.object(enc.urllib.request, "urlopen", side_effect=fake_urlopen), \
             patch.object(enc.time, "sleep", return_value=None):
            data = enc._fetch_gdrive_folder_json("18dwi4aZciU9M3eV4Lr_7QV12l4ycOt65", retries=5)
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(data["items"][0]["id"], "027")

    def test_align_collapses_short_sandwich_flicker(self):
        import reconstruct_audiobooks as ra

        c2285 = " ".join(f"sunny ancient ruin nephis citadel dark{i}" for i in range(45))
        c2287 = " ".join(f"saint sword corrupted fiend obsidian bridge{i}" for i in range(45))
        c2288 = " ".join(f"cassie cohort labyrinth echoes vault parta{i}" for i in range(45))
        c2288_b = " ".join(f"cassie cohort labyrinth echoes vault partb{i}" for i in range(45))
        c2289 = " ".join(f"effie campfire jet weapon frozen harbor{i}" for i in range(45))
        ch_texts = {
            2285: {"number": 2285, "title": "Chapter 2285", "sentences_display": [c2285], "tokens": ra._norm_tokens(c2285)},
            2287: {"number": 2287, "title": "Chapter 2287", "sentences_display": [c2287], "tokens": ra._norm_tokens(c2287)},
            2288: {"number": 2288, "title": "Chapter 2288", "sentences_display": [c2288 + " " + c2288_b], "tokens": ra._norm_tokens(c2288 + " " + c2288_b)},
            2289: {"number": 2289, "title": "Chapter 2289", "sentences_display": [c2289], "tokens": ra._norm_tokens(c2289)},
        }
        ngram_idx = ra.build_chapter_ngram_index(ch_texts, n=4)
        segs = [
            {"start": 0.0, "end": 60.0, "text": c2287},
            {"start": 60.0, "end": 140.0, "text": c2288},
            {"start": 140.0, "end": 151.0, "text": " ".join(f"sunny ancient ruin nephis citadel dark{i}" for i in range(8)) + " random filler words"},  # 11s sandwich flicker
            {"start": 151.0, "end": 235.0, "text": c2288_b},
            {"start": 235.0, "end": 300.0, "text": c2289},
        ]
        res = ra.align_and_audit_segments(
            segs, ch_texts, ngram_idx, total_duration=300.0, hint_range=(2251, 2320)
        )
        timeline = res["chapter_runs"]
        self.assertEqual([t["chapter"] for t in timeline], [2287, 2288, 2289])
        self.assertEqual(res["excluded_spans"], [])
        self.assertFalse(any(a.get("type") == "out_of_order_chapter" for a in res["anomalies"]))
        self.assertTrue(any(a.get("type") == "ignored_outlier_window_match" and a.get("chapter") == 2285 for a in res["anomalies"]))

    def test_restored_youtube_upload_generator_defaults(self):
        paragraphs = [
            "Chapter 3259: A Lofty Guest",
            "On a day like any other, cold winds rose above the fields.",
            "[Skill Acquired]",
            "The realm was located on the far periphery of the Empire.",
        ]
        c_spk, c_disp = ag.chunk_text(paragraphs, max_words=100)
        self.assertEqual(len(c_spk), 1)
        self.assertIn("\n\n", c_spk[0])
        self.assertIn("Skill Acquired,\n\nThe realm", c_spk[0])
        self.assertEqual(len(c_disp), 1)

        cfg_path = os.path.join(REPO_ROOT, "config.json")
        with open(cfg_path, "r", encoding="utf-8") as cf:
            cfg = json.load(cf)
        self.assertEqual(cfg["format"], "opus")
        self.assertEqual(cfg["bitrate"], 64)
        self.assertEqual(cfg["speed"], 1.0)
        self.assertEqual(cfg["latency"], "balanced")
        self.assertEqual(cfg["max_words_per_chunk"], 100)
        self.assertEqual(cfg["threads"], 16)
        self.assertFalse(cfg["expressions"])
        self.assertTrue(cfg["chapter_by_chapter"])
        self.assertTrue(cfg["split_reconstructed_chapters"])
        self.assertEqual(cfg["chapters_per_batch"], 1)
        for removed in ("temperature", "top_p", "chunk_length", "condition_on_previous_chunks", "apply_loudnorm"):
            self.assertNotIn(removed, cfg)

    def test_call_tts_api_clean_mp3_bitrate_mapping(self):
        fake_mp3 = b"ID3" + b"\x00" * 128
        resp_200 = MagicMock(status_code=200, content=fake_mp3)

        with patch("audiobook_generator.requests.post", return_value=resp_200) as mock_post:
            out = ag.call_tts_api("test-key", "Hello Sunny", "voice-1", format="mp3", bitrate=128)
        self.assertEqual(out, fake_mp3)
        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(payload["mp3_bitrate"], 128)
        self.assertEqual(payload["format"], "mp3")

    def test_mastering_avoids_highpass_compression_silenceremove_and_static_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw0 = os.path.join(tmp, "chunk_000.wav")
            raw1 = os.path.join(tmp, "chunk_001.wav")
            with open(raw0, "wb") as f:
                f.write(_make_sine_wav_bytes(0.6))
            with open(raw1, "wb") as f:
                f.write(_make_sine_wav_bytes(0.8))
            out_opus = os.path.join(tmp, "final.opus")
            ffmpeg_cmds = []

            def fake_run(cmd, *args, **kwargs):
                ffmpeg_cmds.append(list(cmd))
                res = MagicMock()
                res.returncode = 0
                res.stderr = '{"input_i": "-21.0", "input_tp": "-3.0", "input_lra": "8.0", "input_thresh": "-31.0", "target_offset": "3.0"}'
                target = cmd[-1]
                if target != "-" and not target.endswith(".txt"):
                    with open(target, "wb") as tf:
                        tf.write(_make_sine_wav_bytes(0.6) if target.endswith(".wav") else b"OggS" + b"\x00" * 1024)
                return res

            with patch("audio_mastering.subprocess.run", side_effect=fake_run), \
                 patch("audio_mastering.create_comfort_noise_wav") as mock_noise:
                audio_mastering.assemble_and_master_chapter(
                    chunk_items=[
                        {"path": raw0, "is_title": True, "scene_break_after": False},
                        {"path": raw1, "is_title": False, "scene_break_after": False},
                    ],
                    cache_dir=tmp,
                    output_path=out_opus,
                    audio_format="opus",
                    bitrate=64,
                )
            mock_noise.assert_not_called()
            filter_args = " ".join(" ".join(c) for c in ffmpeg_cmds)
            self.assertNotIn("highpass=f=75", filter_args)
            self.assertNotIn("acompressor", filter_args)
            self.assertNotIn("areverse", filter_args)
            self.assertNotIn("silenceremove", filter_args)
            self.assertNotIn("loudnorm", filter_args)

    def test_chapter_by_chapter_split_and_boundary_snapping(self):
        import reconstruct_audiobooks as ra

        ch1_txt = " ".join(f"klein crimson moon backlund token{i}" for i in range(40))
        ch2_txt = " ".join(f"roselle diary grey fog sefirah token{i}" for i in range(40))
        chapters = {
            1: {"number": 1, "title": "Chapter 1: Crimson", "sentences_display": [ch1_txt], "tokens": ra._norm_tokens(ch1_txt)},
            2: {"number": 2, "title": "Chapter 2: Situation", "sentences_display": [ch2_txt], "tokens": ra._norm_tokens(ch2_txt)},
        }
        # Explicit spoken "Chapter 2" announcement with pause between 48.0s and 49.4s
        w_segs = [
            {"start": 0.5, "end": 48.0, "text": ch1_txt},
            {"start": 49.4, "end": 51.0, "text": "Chapter 2 Situation"},
            {"start": 51.2, "end": 95.0, "text": ch2_txt},
        ]
        snapped = ra._refine_chapter_boundary_sec(
            {"chapter": 1, "start": 0.0, "end": 50.0},
            {"chapter": 2, "start": 46.0, "end": 95.0},
            w_segs,
            chapters,
        )
        self.assertAlmostEqual(snapped, 48.7, places=2)

        with tempfile.TemporaryDirectory() as tmp:
            fake_chapters = {
                1: {**chapters[1], "opening_tokens": chapters[1]["tokens"][:20]},
                2: {**chapters[2], "opening_tokens": chapters[2]["tokens"][:20]},
            }
            fake_discovered = {
                "audio_items": [{
                    "audio_item": {
                        "id": "lotm_p1",
                        "name": "001 - Lord of the Mysteries Chapter 1-2.mp3",
                        "size": 0,
                        "download": "https://dl.example/001.mp3",
                    }
                }]
            }
            fake_audit = {
                "chapter_runs": [
                    {"chapter": 1, "title": "Chapter 1: Crimson", "start": 0.0, "end": 48.7, "confidence": 0.9},
                    {"chapter": 2, "title": "Chapter 2: Situation", "start": 48.7, "end": 96.0, "confidence": 0.9},
                ],
                "excluded_spans": [],
                "skipped_chapters": [],
                "anomalies": [],
                "needs_manual_review": False,
                "review_reasons": [],
            }
            encoded_calls = []

            def fake_enc(src, keeps, out_opus, **kw):
                encoded_calls.append((keeps, os.path.basename(out_opus)))
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" * 512)
                return True

            def _fake_dl(u, d, **kw):
                with open(d, "wb") as f:
                    f.write(b"\xff\xfb\x90\x00" * 64)

            def _fake_thumb(**kw):
                with open(kw["output_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            records_out = os.path.join(tmp, "records.json")
            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=_fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=96.0), \
                 patch.object(ra, "detect_audio_silences", return_value=[]), \
                 patch.object(ra, "transcribe_audio_cached", return_value=w_segs), \
                 patch.object(ra, "detect_whisper_silence_gaps", return_value=([], [])), \
                 patch.object(ra, "align_and_audit_segments", return_value=fake_audit), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_enc), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=_fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", return_value=[{"id": "c1"}, {"id": "c2"}]) as mock_batch:
                rep = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    parts_filter="1",
                    upload_hf=True,
                    defer_index=True,
                    work_dir=tmp,
                    records_out_path=records_out,
                    split_chapters=True,
                )
            self.assertEqual(len(encoded_calls), 2)
            self.assertEqual(encoded_calls[0][1], "Lord of the Mysteries - Chapter 1 - Crimson.opus")
            self.assertEqual(encoded_calls[1][1], "Lord of the Mysteries - Chapter 2 - Situation.opus")
            self.assertTrue(rep["processed_parts"][0]["chapters_split"])
            self.assertEqual(rep["processed_parts"][0]["chapter_files_generated"], 2)
            mock_batch.assert_called_once()
            self.assertEqual([b["chapter_range"] for b in mock_batch.call_args.kwargs["bundles"]], ["1", "2"])

    def test_upload_bundles_batch_to_hf_chunks_commits(self):
        import hf_uploader as hfu

        with tempfile.TemporaryDirectory() as tmp:
            bundles = []
            for ch in range(1, 4):
                aud = os.path.join(tmp, f"ch{ch}.opus")
                cov = os.path.join(tmp, f"ch{ch}_cover.webp")
                with open(aud, "wb") as f:
                    f.write(f"opus-{ch}".encode())
                with open(cov, "wb") as f:
                    f.write(f"webp-{ch}".encode())
                bundles.append({"audio_path": aud, "cover_path": cov, "chapter_range": str(ch)})

            fake_api = MagicMock()
            with patch.object(hfu, "HfApi", return_value=fake_api), \
                 patch.object(hfu, "CommitOperationAdd", side_effect=lambda **kw: kw), \
                 patch.object(hfu, "_hf_commit_operations") as mock_commit, \
                 patch.object(hfu, "_update_remote_indexes") as mock_idx:
                recs = hfu.upload_bundles_batch_to_hf(
                    bundles=bundles,
                    repo_id="ausable14/DB",
                    token="hf_dummy",
                    path_in_repo="Lord of the Mysteries",
                    series_title="Lord of the Mysteries",
                    defer_index=True,
                    max_files_per_commit=4,
                )
            # 3 chapters x 2 files = 6 files -> 2 commits of <=4 files when max_files_per_commit=4
            self.assertEqual(mock_commit.call_count, 2)
            mock_idx.assert_not_called()
            self.assertEqual(len(recs), 6)
            aud_recs = [r for r in recs if r["role"] == "chapter_audio"]
            self.assertEqual([r["chapters"] for r in aud_recs], [[1], [2], [3]])

    def test_from_audit_reuses_timeline_and_skips_whisper(self):
        import reconstruct_audiobooks as ra

        ch1_txt = " ".join(f"klein crimson token{i}" for i in range(25))
        fake_chapters = {
            1: {"number": 1, "title": "Chapter 1: Crimson", "sentences_display": [ch1_txt], "tokens": ra._norm_tokens(ch1_txt), "opening_tokens": ra._norm_tokens(ch1_txt)[:12]},
        }
        fake_discovered = {
            "audio_items": [{
                "audio_item": {
                    "id": "p8",
                    "name": "008 - Lord of the Mysteries Chapter 1-1.mp3",
                    "size": 0,
                    "download": "https://dl.example/008.mp3",
                }
            }]
        }
        cached_audit = {
            "novel": "Lord of the Mysteries",
            "processed_parts": [{
                "part": 8,
                "aligned_range": "1",
                "chapter_timeline": [{"chapter": 1, "start": 0.0, "end": 12.0}],
                "excluded_spans": [],
                "skipped_chapters": [],
                "non_speech_gaps": [],
                "needs_manual_review": False,
                "review_reasons": [],
            }],
        }

        with tempfile.TemporaryDirectory() as tmp:
            audit_in = os.path.join(tmp, "pre_audit.json")
            with open(audit_in, "w", encoding="utf-8") as f:
                json.dump(cached_audit, f)

            def _fake_dl(u, d, **kw):
                with open(d, "wb") as df:
                    df.write(b"\xff\xfb\x90\x00" * 32)

            def _fake_enc(src, keeps, out_opus, **kw):
                with open(out_opus, "wb") as of:
                    of.write(b"OggS" * 128)
                return True

            def _fake_thumb(**kw):
                with open(kw["output_path"], "wb") as tf:
                    tf.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=_fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=12.0), \
                 patch.object(ra, "transcribe_audio_cached") as mock_whisper, \
                 patch.object(ra, "detect_audio_silences") as mock_sil, \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=_fake_enc), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=_fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundle_to_hf", return_value={"all": [{"id": "rec_c1"}]}) as mock_up:
                rep = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    parts_filter="8",
                    upload_hf=True,
                    defer_index=True,
                    work_dir=tmp,
                    split_chapters=True,
                    from_audit=audit_in,
                )
            mock_whisper.assert_not_called()
            mock_sil.assert_not_called()
            mock_up.assert_called_once()
            self.assertEqual(rep["processed_parts"][0]["part"], 8)

    def test_generate_and_upload_defaults_to_chapter_by_chapter_even_with_part_num(self):
        import generate_and_upload as gau

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = os.path.join(tmp, "chapters")
            os.makedirs(ch_dir)
            for c in (1, 2, 3, 4):
                with open(os.path.join(ch_dir, f"Chapter {c} - Test.txt"), "w", encoding="utf-8") as f:
                    f.write("Hello world.")

            seen_single = []
            with patch.object(gau, "process_single_chapter", side_effect=lambda p, **kw: seen_single.append(os.path.basename(p)) or True) as mock_single, \
                 patch.object(gau, "process_multi_chapter_compilation") as mock_multi, \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "none", "--part", "1", "--total-parts", "2"]):
                gau.main()

            mock_multi.assert_not_called()
            self.assertEqual(mock_single.call_count, 2)
            self.assertEqual(sorted(seen_single), ["Chapter 1 - Test.txt", "Chapter 2 - Test.txt"])

    def test_boundary_chapter_stitching_across_parts_and_slices(self):
        import reconstruct_audiobooks as ra

        long_txt = " ".join(f"klein benson melissa moretti tingen token{i}" for i in range(400))  # 2000 words -> ~816s expected
        fake_chapters = {
            694: {"number": 694, "title": "Chapter 694: Burn", "sentences_display": [long_txt], "tokens": ra._norm_tokens(long_txt), "opening_tokens": ra._norm_tokens(long_txt)[:12]},
            695: {"number": 695, "title": "Chapter 695: Contrast", "sentences_display": [long_txt], "tokens": ra._norm_tokens(long_txt), "opening_tokens": ra._norm_tokens(long_txt)[:12]},
            696: {"number": 696, "title": "Chapter 696: Guardian", "sentences_display": [long_txt], "tokens": ra._norm_tokens(long_txt), "opening_tokens": ra._norm_tokens(long_txt)[:12]},
        }
        exp_dur = ra._expected_chapter_duration_sec(fake_chapters[695])
        self.assertTrue(ra._should_stitch_boundary_pair(502.4, 366.3, exp_dur))
        self.assertFalse(ra._should_stitch_boundary_pair(800.0, 790.0, exp_dur))
        self.assertFalse(ra._should_stitch_boundary_pair(10.0, 800.0, exp_dur))

        # Test cross-slice duplicate resolution inside merge_collected_records
        with tempfile.TemporaryDirectory() as tmp:
            rec_a = {
                "id": "head695", "role": "chapter_audio",
                "original_name": "Lord of the Mysteries - Chapter 695 - Contrast.opus",
                "chapters": [695], "source_part": 16, "duration_sec": 502.4, "size_mb": 4.34,
                "direct_url": "https://hf.example/head.dat", "uploaded_at": "2026-12-03T07:40:00Z",
            }
            cov_a = {"id": "ch1", "role": "cover", "original_name": "Lord of the Mysteries - Chapter 695 - Contrast_cover.webp", "uploaded_at": "2026-12-03T07:40:00Z"}
            rec_b = {
                "id": "tail695", "role": "chapter_audio",
                "original_name": "Lord of the Mysteries - Chapter 695 - Contrast.opus",
                "chapters": [695], "source_part": 17, "duration_sec": 366.3, "size_mb": 3.19,
                "direct_url": "https://hf.example/tail.dat", "uploaded_at": "2026-12-03T07:43:00Z",
            }
            cov_b = {"id": "ct1", "role": "cover", "original_name": "Lord of the Mysteries - Chapter 695 - Contrast_cover.webp", "uploaded_at": "2026-12-03T07:43:00Z"}
            with open(os.path.join(tmp, "records_p16.json"), "w") as f:
                json.dump({"novel": "Lord of the Mysteries", "records": [rec_a, cov_a]}, f)
            with open(os.path.join(tmp, "records_p17.json"), "w") as f:
                json.dump({"novel": "Lord of the Mysteries", "records": [rec_b, cov_b]}, f)

            def fake_dl(url, dest, **kw):
                with open(dest, "wb") as df:
                    df.write(b"OggS" * 64)
                return dest

            def fake_dur(p):
                if "head" in p:
                    return 502.4
                if "tail" in p:
                    return 366.3
                return 868.7

            def fake_concat(h, t, out_p, **kw):
                with open(out_p, "wb") as df:
                    df.write(b"OggS" * 128)
                return True

            def fake_thumb(**kw):
                with open(kw["output_path"], "wb") as df:
                    df.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            stitched_rec = {
                "id": "stitched695", "role": "chapter_audio",
                "original_name": "Lord of the Mysteries - Chapter 695 - Contrast.opus",
                "chapters": [695], "duration_sec": 868.7,
            }
            seen_merged = []
            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = lambda token=None: object()
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                 patch.object(ra, "_download_hf_asset", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", side_effect=fake_dur), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, {})), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "_concat_opus_fragments", side_effect=fake_concat) as mock_cat, \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundle_to_hf", return_value={"all": [stitched_rec]}), \
                 patch.object(ra, "_update_remote_indexes", side_effect=lambda api, r, rt, t, f, recs: seen_merged.extend(recs)), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[{"role": "series_cover"}, {"role": "series_poster"}]):
                out = ra.merge_collected_records(tmp, target_novel="Lord of the Mysteries")
            mock_cat.assert_called_once()
            self.assertEqual(out, {"Lord of the Mysteries": 1})
            self.assertEqual(len(seen_merged), 1)
            self.assertEqual(seen_merged[0]["id"], "stitched695")

        # Verify reconstruct_novel stitches Part 7 tail + existing HF Part 8 Ch 303 head
        with tempfile.TemporaryDirectory() as tmp2:
            ch303_txt = " ".join(f"klein rookie tingen club tarot token{i}" for i in range(400))  # ~2000 words -> ~816s expected
            ch_map2 = {
                302: {"number": 302, "title": "Chapter 302: Clue", "sentences_display": [ch303_txt], "tokens": ra._norm_tokens(ch303_txt), "opening_tokens": ra._norm_tokens(ch303_txt)[:12]},
                303: {"number": 303, "title": "Chapter 303: Rookie", "sentences_display": [ch303_txt], "tokens": ra._norm_tokens(ch303_txt), "opening_tokens": ra._norm_tokens(ch303_txt)[:12]},
            }
            fake_disc2 = {
                "audio_items": [{
                    "audio_item": {"id": "p7", "name": "007 - Lord of the Mysteries Chapter 302-303.mp3", "size": 0, "download": "https://dl.example/007.mp3"}
                }]
            }
            existing_303 = [{
                "role": "chapter_audio",
                "original_name": "Lord of the Mysteries - Chapter 303 - Rookie.opus",
                "chapters": [303], "size_mb": 5.20, "direct_url": "https://hf.example/303_p8.dat",
            }]
            p7_audit = {
                "chapter_runs": [
                    {"chapter": 302, "title": "Chapter 302: Clue", "start": 0.0, "end": 780.0, "confidence": 0.9},
                    {"chapter": 303, "title": "Chapter 303: Rookie", "start": 780.0, "end": 965.0, "confidence": 0.9},  # 185s head
                ],
                "excluded_spans": [], "skipped_chapters": [], "anomalies": [],
                "needs_manual_review": False, "review_reasons": [],
            }

            def _dl_mp3(u, d, **kw):
                with open(d, "wb") as df:
                    df.write(b"\xff\xfb\x90\x00" * 32)

            def _dl_hf(u, d, **kw):
                with open(d, "wb") as df:
                    df.write(b"OggS" * 64)
                return d

            def _enc(src, keeps, out_opus, **kw):
                with open(out_opus, "wb") as df:
                    df.write(b"OggS" * 64)
                return True

            def _dur(p):
                if ".hf_prev_ch_303" in p:
                    return 624.1
                if ".cur_frag_ch_303" in p:
                    return 185.0
                if ".stitched_ch_303" in p or "Chapter 303" in p:
                    return 809.1
                return 965.0

            concat_orders = []
            def _cat(h, t, o, **kw):
                concat_orders.append((os.path.basename(h), os.path.basename(t)))
                with open(o, "wb") as df:
                    df.write(b"OggS" * 128)
                return True

            def _th(**kw):
                with open(kw["output_path"], "wb") as df:
                    df.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(ch_map2, fake_disc2)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=existing_303), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=_dl_mp3), \
                 patch.object(ra, "_download_hf_asset", side_effect=_dl_hf), \
                 patch.object(ra, "get_audio_duration", side_effect=_dur), \
                 patch.object(ra, "detect_audio_silences", return_value=[]), \
                 patch.object(ra, "transcribe_audio_cached", return_value=[]), \
                 patch.object(ra, "detect_whisper_silence_gaps", return_value=([], [])), \
                 patch.object(ra, "align_and_audit_segments", return_value=p7_audit), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=_enc), \
                 patch.object(ra, "_concat_opus_fragments", side_effect=_cat), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=_th), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", return_value=[{"id": "c302"}, {"id": "c303"}]) as mock_b2:
                rep2 = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries", parts_filter="7",
                    upload_hf=True, defer_index=True, work_dir=tmp2, split_chapters=True,
                )
            self.assertEqual(concat_orders, [(".cur_frag_ch_303.opus", ".hf_prev_ch_303.opus")])
            self.assertEqual([b["chapter_range"] for b in mock_b2.call_args.kwargs["bundles"]], ["302", "303"])
            self.assertEqual(mock_b2.call_args.kwargs["bundles"][1]["extra_meta"]["duration_sec"], 809.1)

    def test_sync_split_operations_and_stall_fallback(self):
        import trigger_novels_stream_sync as sync_cli

        calls = []
        def fake_trigger(**kw):
            calls.append(kw["operations"])
            return {"ok": True, "ops": kw["operations"]}

        with patch.object(sync_cli, "trigger_and_wait_sync", side_effect=fake_trigger):
            res = sync_cli.sync_novels_individually(
                api_key="test-key",
                novel_ids=["lord-of-the-mysteries"],
                operations=["audiobook_metadata", "new_chapter_detect", "covers"],
                split_operations=True,
                stall_timeout_sec=90.0,
                sync_fallback=True,
            )
        self.assertEqual(len(res), 3)
        self.assertEqual(calls, [["audiobook_metadata"], ["new_chapter_detect"], ["covers"]])

        # Verify stalled running job triggers async=False fallback
        reqs = []
        def fake_api(url, api_key, method="GET", payload=None, timeout=30):
            reqs.append((method, url, payload))
            if url.endswith("/api/ext/novels"):
                return {"novels": [{"id": "lord-of-the-mysteries"}]}
            if method == "POST" and payload.get("async") is True:
                return {"ok": True, "accepted": True, "jobId": "job_stall", "statusUrl": "/api/ext/sync/job_stall"}
            if method == "GET":
                return {"ok": True, "job": {"id": "job_stall", "status": "running", "processedNovels": 0, "totalNovels": 1}}
            return {"ok": True, "syncCompleted": True}

        t_vals = iter([0.0, 0.1, 1.0, 5.0])
        with patch.object(sync_cli, "_api_request", side_effect=fake_api), \
             patch("trigger_novels_stream_sync.time.monotonic", side_effect=lambda: next(t_vals, 5.0)), \
             patch("trigger_novels_stream_sync.time.sleep", return_value=None):
            out = sync_cli.trigger_and_wait_sync(
                api_key="test-key",
                novel_ids=["lord-of-the-mysteries"],
                operations=["audiobook_metadata"],
                stall_timeout_sec=2.0,
                sync_fallback=True,
            )
        self.assertTrue(out["syncCompleted"])
        self.assertEqual(reqs[-1][2]["async"], False)

    def test_purge_novel_chapters_on_hf_keeps_series_assets_and_chunks_deletes(self):
        import hf_uploader as hfu

        db_records = [
            {"id": "cov1", "role": "series_cover", "path": "Lord of the Mysteries/cover.dat"},
            {"id": "pos1", "role": "series_poster", "path": "Lord of the Mysteries/poster.dat"},
            {"id": "ch1", "role": "chapter_audio", "path": "Lord of the Mysteries/ch1.dat"},
            {"id": "sub1", "role": "subtitles", "path": "Lord of the Mysteries/sub1.dat"},
        ]
        repo_files = [
            "Lord of the Mysteries/db.json",
            "Lord of the Mysteries/index.html",
            "Lord of the Mysteries/cover.dat",
            "Lord of the Mysteries/poster.dat",
            "Lord of the Mysteries/ch1.dat",
            "Lord of the Mysteries/sub1.dat",
            "Lord of the Mysteries/orphan_unindexed.dat",
            "Shadow Slave/keep_other_novel.dat",
        ]
        commit_calls = []

        class FakeApi:
            def __init__(self, token=None):
                pass
            def list_repo_files(self, **kw):
                return list(repo_files)
            def create_commit(self, **kw):
                commit_calls.append(kw["operations"])
                return True

        with tempfile.TemporaryDirectory() as tmp:
            db_p = os.path.join(tmp, "db.json")
            with open(db_p, "w", encoding="utf-8") as f:
                json.dump(db_records, f)

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(hfu, "HfApi", FakeApi), \
                 patch.object(hfu, "hf_hub_download", return_value=db_p), \
                 patch.object(hfu, "CommitOperationAdd", lambda path_in_repo, path_or_fileobj: ("add", path_in_repo, json.load(open(path_or_fileobj)))), \
                 patch.object(hfu, "CommitOperationDelete", lambda path_in_repo: ("del", path_in_repo)):
                res = hfu.purge_novel_chapters_on_hf("Lord of the Mysteries", max_deletes_per_commit=2)

        self.assertEqual(res["kept_records"], 2)
        self.assertEqual(res["deleted_files"], 3)
        self.assertEqual(res["commits"], 2)
        self.assertEqual(len(commit_calls), 3)
        self.assertEqual(commit_calls[0][0][0], "add")
        self.assertEqual([r["role"] for r in commit_calls[0][0][2]], ["series_cover", "series_poster"])
        deleted = [op[1] for batch in commit_calls[1:] for op in batch]
        self.assertEqual(deleted, [
            "Lord of the Mysteries/ch1.dat",
            "Lord of the Mysteries/orphan_unindexed.dat",
            "Lord of the Mysteries/sub1.dat",
        ])

    def test_purge_specific_chapters_on_hf_preserves_other_chapters_and_series_assets(self):
        import hf_uploader as hfu

        db_records = [
            {"id": "cov0", "role": "series_cover", "original_name": "cover.webp", "path": "Shadow Slave/cov0.dat"},
            {"id": "pos0", "role": "series_poster", "original_name": "poster.webp", "path": "Shadow Slave/pos0.dat"},
            {"id": "zip1", "role": "chapter_zip", "original_name": "Shadow Slave - Chapters 1-50.zip", "path": "Shadow Slave/zip1.dat", "chapters": list(range(1, 51))},
            {"id": "real1", "role": "chapter_audio", "original_name": "Shadow Slave - Chapter 3263 - Fallen Tyrant.opus", "path": "Shadow Slave/real1.dat", "chapters": [3263]},
            {"id": "fake8887a", "original_name": "Shadow Slave - Chapter 8887_ status.opus", "path": "Shadow Slave/fake8887a.dat"},
            {"id": "fake8887s", "original_name": "Shadow Slave - Chapter 8887_ status_subtitles.srt", "path": "Shadow Slave/fake8887s.dat"},
            {"id": "fake8888a", "original_name": "Shadow Slave - Chapter 8888_ status.opus", "path": "Shadow Slave/fake8888a.dat"},
            {"id": "fake9999a", "role": "audio", "original_name": "Shadow Slave - Chapter 9999_ DEMO.opus", "path": "Shadow Slave/fake9999a.dat"},
            {"id": "fake9999c", "role": "cover", "original_name": "Shadow Slave - Chapter 9999_ DEMO_cover.webp", "path": "Shadow Slave/fake9999c.dat"},
        ]
        repo_files = [
            "Shadow Slave/db.json",
            "Shadow Slave/cov0.dat",
            "Shadow Slave/pos0.dat",
            "Shadow Slave/zip1.dat",
            "Shadow Slave/real1.dat",
            "Shadow Slave/fake8887a.dat",
            "Shadow Slave/fake8887s.dat",
            "Shadow Slave/fake8888a.dat",
            "Shadow Slave/fake9999a.dat",
            "Shadow Slave/fake9999c.dat",
        ]
        commit_calls = []

        class FakeApi:
            def __init__(self, token=None):
                pass
            def list_repo_files(self, **kw):
                return list(repo_files)
            def create_commit(self, **kw):
                commit_calls.append(kw["operations"])
                return True

        with tempfile.TemporaryDirectory() as tmp:
            db_p = os.path.join(tmp, "db.json")
            with open(db_p, "w", encoding="utf-8") as f:
                json.dump(db_records, f)

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(hfu, "HfApi", FakeApi), \
                 patch.object(hfu, "hf_hub_download", return_value=db_p), \
                 patch.object(hfu, "CommitOperationAdd", lambda path_in_repo, path_or_fileobj: ("add", path_in_repo, json.load(open(path_or_fileobj)))), \
                 patch.object(hfu, "CommitOperationDelete", lambda path_in_repo: ("del", path_in_repo)):
                dry_res = hfu.purge_novel_chapters_on_hf("Shadow Slave", chapters_filter="8887,8888,9999", dry_run=True)
                self.assertEqual(commit_calls, [])
                self.assertEqual(dry_res["matched_records"], 5)
                self.assertEqual(dry_res["deleted_files"], 5)
                self.assertEqual(dry_res["kept_records"], 4)

                res = hfu.purge_novel_chapters_on_hf("Shadow Slave", chapters_filter="8887,8888,9999")
                with self.assertRaises(ValueError):
                    hfu.purge_novel_chapters_on_hf("Shadow Slave", chapters_filter="invalid-spec")

        self.assertEqual(res["kept_records"], 4)
        self.assertEqual(res["matched_records"], 5)
        self.assertEqual(res["deleted_files"], 5)
        kept_ids = [r["id"] for r in commit_calls[0][0][2]]
        self.assertEqual(kept_ids, ["cov0", "pos0", "zip1", "real1"])
        deleted_paths = [op[1] for batch in commit_calls[1:] for op in batch]
        self.assertEqual(deleted_paths, [
            "Shadow Slave/fake8887a.dat",
            "Shadow Slave/fake8887s.dat",
            "Shadow Slave/fake8888a.dat",
            "Shadow Slave/fake9999a.dat",
            "Shadow Slave/fake9999c.dat",
        ])

    def test_lotm_precomputed_audit_covers_parts_1_to_33_cleanly(self):
        audit_path = os.path.join(REPO_ROOT, "audits", "lotm_precomputed.json")
        self.assertTrue(os.path.exists(audit_path))
        with open(audit_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data.get("novel"), "Lord of the Mysteries")
        pps = data.get("processed_parts", [])
        self.assertEqual([p["part"] for p in pps], list(range(1, 34)))

        all_chs = set()
        by_part = {}
        for pp in pps:
            pnum = int(pp["part"])
            tl = pp["chapter_timeline"]
            self.assertTrue(tl, f"Part {pnum} has empty timeline")
            for idx, item in enumerate(tl):
                if idx > 0:
                    self.assertEqual(item["chapter"], tl[idx - 1]["chapter"] + 1)
                    self.assertEqual(item["start"], tl[idx - 1]["end"])
                if item["end"] is not None:
                    self.assertGreater(item["end"], item["start"])
                all_chs.add(int(item["chapter"]))
            by_part[pnum] = pp

        self.assertEqual(len(all_chs), 1361)
        self.assertEqual(min(all_chs), 1)
        self.assertEqual(max(all_chs), 1401)
        # Key anomaly & boundary checks (Parts 1-21)
        self.assertEqual(by_part[1]["chapter_timeline"][0]["start"], 65.0)
        self.assertEqual(by_part[15]["chapter_timeline"][0], {"chapter": 634, "start": 0.0, "end": 815.0, "confidence": 1.0})
        ch835 = next(x for x in by_part[19]["chapter_timeline"] if x["chapter"] == 835)
        self.assertEqual(ch835["start"], 32497.0)
        ch873 = next(x for x in by_part[20]["chapter_timeline"] if x["chapter"] == 873)
        self.assertEqual(ch873["start"], 19826.0)
        self.assertEqual(by_part[21]["chapter_timeline"][-1]["chapter"], 915)
        self.assertEqual(by_part[21]["chapter_timeline"][-1]["end"], 20585.0)
        # Key boundary, shift fix, and missing-chapter checks (Parts 22-33)
        self.assertEqual(by_part[22]["chapter_timeline"][0], {"chapter": 935, "start": 176.0, "end": 964.0, "confidence": 1.0})
        self.assertEqual(by_part[23]["chapter_timeline"][0], {"chapter": 977, "start": 0.0, "end": 586.0, "confidence": 1.0})
        self.assertEqual(by_part[25]["chapter_timeline"][0], {"chapter": 1062, "start": 64.0, "end": 699.0, "confidence": 1.0})
        self.assertEqual(by_part[25]["chapter_timeline"][1], {"chapter": 1063, "start": 699.0, "end": 1529.0, "confidence": 1.0})
        self.assertEqual(by_part[28]["chapter_timeline"][0], {"chapter": 1169, "start": 0.0, "end": 844.0, "confidence": 1.0})
        self.assertEqual(by_part[29]["chapter_timeline"][0], {"chapter": 1211, "start": 85.0, "end": 795.0, "confidence": 1.0})
        self.assertEqual(by_part[29]["chapter_timeline"][-1]["chapter"], 1250)
        self.assertEqual(by_part[29]["skipped_chapters"], [1251])
        self.assertTrue(by_part[30]["needs_manual_review"])
        self.assertEqual(by_part[30]["chapter_timeline"][0], {"chapter": 1252, "start": 630.0, "end": 1443.0, "confidence": 1.0})
        self.assertEqual(by_part[31]["chapter_timeline"][0], {"chapter": 1259, "start": 0.0, "end": 152.0, "confidence": 1.0})
        self.assertEqual(by_part[32]["chapter_timeline"][0], {"chapter": 1313, "start": 2.0, "end": 727.0, "confidence": 1.0})
        self.assertEqual(by_part[32]["chapter_timeline"][1], {"chapter": 1314, "start": 727.0, "end": 1581.0, "confidence": 1.0})
        self.assertEqual(by_part[33]["chapter_timeline"][0], {"chapter": 1350, "start": 0.0, "end": 581.0, "confidence": 1.0})
        self.assertEqual(by_part[33]["chapter_timeline"][-1]["chapter"], 1401)
        self.assertIsNone(by_part[33]["chapter_timeline"][-1]["end"])

    def test_reconstruct_batch_chapters_and_require_cached_audit_skips_whisper(self):
        import contextlib
        import shutil
        import subprocess as sp
        import reconstruct_audiobooks as ra

        has_ffmpeg = bool(shutil.which("ffmpeg"))

        fake_chapters = {}
        for ch in range(1, 10):
            # 125w (~51s) for normal chapters, 260w (~106s) for split Ch 3 (~60s + 45s)
            repeat_n = 85 if ch == 3 else 42
            txt = " ".join(f"klein chapter{ch} token{i}" for i in range(repeat_n))
            fake_chapters[ch] = {
                "number": ch,
                "title": f"Chapter {ch}: Title {ch}",
                "sentences_display": [txt],
                "tokens": ra._norm_tokens(txt),
                "opening_tokens": ra._norm_tokens(txt)[:24],
            }

        fake_discovered = {
            "audio_items": [
                {"audio_item": {"id": "p1", "name": "001 - Lord of the Mysteries Chapter 1-3.mp3", "size": 0, "download": "https://dl.example/p1.mp3"}},
                {"audio_item": {"id": "p2", "name": "002 - Lord of the Mysteries Chapter 4-6.mp3", "size": 0, "download": "https://dl.example/p2.mp3"}},
                {"audio_item": {"id": "p3", "name": "003 - Lord of the Mysteries Chapter 7-9.mp3", "size": 0, "download": "https://dl.example/p3.mp3"}},
            ]
        }

        cached_doc = {
            "novel": "Lord of the Mysteries",
            "processed_parts": [
                {
                    "part": 1,
                    "chapter_timeline": [
                        {"chapter": 1, "start": 10.0, "end": 60.0},
                        {"chapter": 2, "start": 60.0, "end": 120.0},
                        {"chapter": 3, "start": 120.0, "end": None},
                    ],
                    "excluded_spans": [{"start": 0.0, "end": 10.0, "reason": "youtube_intro_cut"}],
                },
                {
                    "part": 2,
                    "chapter_timeline": [
                        {"chapter": 3, "start": 0.0, "end": 45.0},
                        {"chapter": 4, "start": 45.0, "end": 100.0},
                        {"chapter": 5, "start": 100.0, "end": 150.0},
                        {"chapter": 6, "start": 150.0, "end": None},
                    ],
                    "excluded_spans": [],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            audit_json = os.path.join(tmp, "cached_audit.json")
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump(cached_doc, f)

            src_mp3 = os.path.join(tmp, "sample.mp3")
            if has_ffmpeg:
                sp.run([
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "sine=frequency=330:duration=180",
                    "-c:a", "libmp3lame", "-b:a", "32k", src_mp3,
                ], check=True)
            else:
                with open(src_mp3, "wb") as f:
                    f.write(b"\xff\xfb\x90\x00" * 512)

            dur_map = {os.path.abspath(src_mp3): 180.0}

            def _fake_dur(p):
                ap = os.path.abspath(p)
                if ap in dur_map:
                    return dur_map[ap]
                if "mp3" in ap.lower():
                    return 180.0
                return 60.0

            def _fake_reencode(s_mp3, keeps, out_opus, **kw):
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" * 512)
                dur_map[os.path.abspath(out_opus)] = max(0.5, sum(b - a for a, b in keeps))
                return True

            def _fake_concat(h_p, t_p, out_p, **kw):
                with open(out_p, "wb") as f:
                    f.write(b"OggS" * 512)
                dur_map[os.path.abspath(out_p)] = _fake_dur(h_p) + _fake_dur(t_p)
                return True

            def _fake_thumb(**kw):
                with open(kw["output_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            dl_parts = []
            def fake_dl(url, dest_path, expected_size=None, retries=4):
                dl_parts.append(os.path.basename(dest_path))
                shutil.copy2(src_mp3, dest_path)

            uploaded_batches = []
            def fake_upload_batch(*, bundles, **kw):
                out = []
                for b in bundles:
                    ch_n = int(b["chapter_range"])
                    dur_s = (ra.get_audio_duration(b["audio_path"]) if has_ffmpeg else _fake_dur(b["audio_path"])) or 0.0
                    uploaded_batches.append((ch_n, round(dur_s, 1)))
                    out.append({"role": "chapter_audio", "chapters": [ch_n], "original_name": os.path.basename(b["audio_path"]), "path": f"Lord of the Mysteries/{ch_n}.dat", "duration_sec": dur_s, "size_mb": 0.5})
                return out

            def fake_upload_single(*, chapter_range, audio_path, **kw):
                ch_n = int(chapter_range)
                dur_s = (ra.get_audio_duration(audio_path) if has_ffmpeg else _fake_dur(audio_path)) or 0.0
                uploaded_batches.append((ch_n, round(dur_s, 1)))
                return {"all": [{"role": "chapter_audio", "chapters": [ch_n], "original_name": os.path.basename(audio_path), "path": f"Lord of the Mysteries/{ch_n}.dat", "duration_sec": dur_s, "size_mb": 0.5}]}

            @contextlib.contextmanager
            def _maybe_mock_ffmpeg():
                if has_ffmpeg:
                    yield
                else:
                    orig_shutil_copy = ra.shutil.copy2
                    def _copy_track(src, dst, *a, **kw):
                        res = orig_shutil_copy(src, dst, *a, **kw)
                        if os.path.abspath(src) in dur_map:
                            dur_map[os.path.abspath(dst)] = dur_map[os.path.abspath(src)]
                        return res
                    with patch.object(ra, "get_audio_duration", side_effect=_fake_dur), \
                         patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=_fake_reencode), \
                         patch.object(ra, "_concat_opus_fragments", side_effect=_fake_concat), \
                         patch.object(ra, "generate_chapter_thumbnail", side_effect=_fake_thumb), \
                         patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                         patch.object(ra, "embed_cover_in_audio", return_value=True), \
                         patch.object(ra.shutil, "copy2", side_effect=_copy_track):
                        yield

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[{"role": "series_cover"}, {"role": "series_poster"}]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "transcribe_audio_cached", side_effect=AssertionError("Whisper should never run")) as mock_w, \
                 patch.object(ra, "detect_audio_silences", side_effect=AssertionError("Silence detection should never run")), \
                 patch.object(ra, "generate_series_assets_bundle", side_effect=AssertionError("Existing covers should not regenerate")), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=fake_upload_batch), \
                 patch.object(ra, "upload_bundle_to_hf", side_effect=fake_upload_single), \
                 _maybe_mock_ffmpeg():
                rep1 = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "run1"),
                    from_audit=audit_json,
                    max_chapters=4,
                    require_cached_audit=True,
                )
            mock_w.assert_not_called()
            # Part 3 has no cached audit and must never be downloaded; Ch 1, 2, stitched 3 (~105s), 4 uploaded (not 5, 6)
            self.assertEqual(len(dl_parts), 2)
            self.assertEqual([c for c, _ in uploaded_batches], [1, 2, 3, 4])
            ch3_dur = dict(uploaded_batches)[3]
            self.assertGreater(ch3_dur, 95.0)
            self.assertLess(ch3_dur, 112.0)
            self.assertEqual(sum(p.get("chapter_files_generated", 0) for p in rep1["processed_parts"]), 4)

            # Second daily run with Ch 1..4 already on HF: must skip Part 1 without downloading and upload only Ch 5 & 6
            hf_after_batch1 = [
                {"role": "series_cover"},
                {"role": "series_poster"},
                *[{"role": "chapter_audio", "chapters": [c], "original_name": f"Lord of the Mysteries - Chapter {c}.opus", "duration_sec": d, "size_mb": 0.5} for c, d in uploaded_batches],
            ]
            dl_parts.clear()
            uploaded_batches.clear()
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=hf_after_batch1), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "transcribe_audio_cached", side_effect=AssertionError("Whisper should never run")), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=fake_upload_batch), \
                 patch.object(ra, "upload_bundle_to_hf", side_effect=fake_upload_single), \
                 _maybe_mock_ffmpeg():
                ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "run2"),
                    from_audit=audit_json,
                    max_chapters=4,
                    require_cached_audit=True,
                )
            self.assertEqual(len(dl_parts), 1)
            self.assertIn("002", dl_parts[0])
            self.assertEqual([c for c, _ in uploaded_batches], [5, 6])

    def test_trigger_novels_stream_sync_retries_409_conflict_cleanly(self):
        import io
        import urllib.error as _uerr
        import trigger_novels_stream_sync as ns

        calls = {"post": 0}
        def fake_api(url, api_key, method="GET", payload=None, timeout=30):
            if url.endswith("/api/ext/novels"):
                return {"novels": [{"id": "lord-of-the-mysteries"}]}
            if method == "POST" and url.endswith("/api/ext/sync"):
                calls["post"] += 1
                if calls["post"] == 1:
                    raise _uerr.HTTPError(url, 409, "Conflict", None, io.BytesIO(b'{"error":"active"}'))
                return {"ok": True, "jobId": "j_123", "statusUrl": "/api/ext/sync/j_123"}
            return {"job": {"status": "completed", "processedNovels": 1, "totalNovels": 1}}

        with patch.object(ns, "_api_request", side_effect=fake_api), \
             patch.object(ns.time, "sleep", return_value=None):
            res = ns.trigger_and_wait_sync(
                api_key="ns_test",
                novel_ids=["lord-of-the-mysteries"],
                operations=["audiobook_metadata"],
                poll_interval_sec=0.01,
            )
        self.assertEqual(calls["post"], 2)
        self.assertEqual(res["job"]["status"], "completed")


class TestZipBundlingAndRepackaging(unittest.TestCase):
    def test_package_chapters_bundle_into_zip_uses_zip_stored_exact_offsets(self):
        import zipfile
        import hf_uploader as hfu

        with tempfile.TemporaryDirectory() as tmp:
            ch1_audio = os.path.join(tmp, "Lord of the Mysteries - Chapter 1 - Crimson.opus")
            ch1_cover = os.path.join(tmp, "Lord of the Mysteries - Chapter 1 - Crimson_cover.webp")
            ch1_srt = os.path.join(tmp, "Lord of the Mysteries - Chapter 1 - Crimson_subtitles.srt")
            ch2_audio = os.path.join(tmp, "Lord of the Mysteries - Chapter 2 - Situation.opus")
            ch2_lrc = os.path.join(tmp, "Lord of the Mysteries - Chapter 2 - Situation_subtitles.lrc")

            payloads = {
                ch1_audio: b"OggS\x00\x02ch1-audio-binary-" + b"A" * 512,
                ch1_cover: b"RIFF\x00\x00\x00\x00WEBPVP8 ch1-cov",
                ch1_srt: b"1\n00:00:00,000 --> 00:00:02,000\nCrimson\n",
                ch2_audio: b"OggS\x00\x02ch2-audio-binary-" + b"B" * 768,
                ch2_lrc: b"[00:00.00]Situation\n",
            }
            for fp, data in payloads.items():
                with open(fp, "wb") as f:
                    f.write(data)

            bundles = [
                {
                    "audio_path": ch1_audio,
                    "cover_path": ch1_cover,
                    "srt_path": ch1_srt,
                    "chapter_range": "1",
                    "extra_meta": {"chapters": [1], "duration_sec": 120.5},
                },
                {
                    "audio_path": ch2_audio,
                    "lrc_path": ch2_lrc,
                    "chapter_range": "2",
                    "extra_meta": {"chapters": [2], "duration_sec": 140.25},
                },
            ]
            zip_out = os.path.join(tmp, "Lord of the Mysteries - Chapters 1-2.zip")
            out_path, entries_meta = hfu.package_chapters_bundle_into_zip(
                zip_output_path=zip_out,
                bundles=bundles,
                series_title="Lord of the Mysteries",
                chapter_range="1-2",
            )
            self.assertEqual(out_path, zip_out)
            self.assertTrue(os.path.exists(zip_out))

            with zipfile.ZipFile(zip_out, "r") as zf:
                for zinfo in zf.infolist():
                    self.assertEqual(zinfo.compress_type, zipfile.ZIP_STORED)
                self.assertIn("manifest.json", zf.namelist())
                manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                self.assertEqual(manifest["archive_format"], "zip_stored")
                self.assertEqual(manifest["chapters"], [1, 2])

            with open(zip_out, "rb") as fp:
                raw_zip = fp.read()

            by_name = {os.path.basename(k): v for k, v in payloads.items()}
            self.assertEqual(len(entries_meta), len(payloads))
            for em in entries_meta:
                off = em["offset"]
                length = em["length"]
                expected_bytes = by_name[em["original_name"]]
                self.assertEqual(length, len(expected_bytes))
                self.assertEqual(raw_zip[off : off + length], expected_bytes)

    def test_upload_zip_bundles_to_hf_chunks_and_notifies_telegram(self):
        import hf_uploader as hfu

        commits = []
        tg_calls = []

        class FakeApi:
            def __init__(self, token=None):
                pass
            def create_commit(self, **kw):
                commits.append(kw["operations"])
                return True

        with tempfile.TemporaryDirectory() as tmp:
            bundles = []
            for ch in (1, 2, 3):
                ap = os.path.join(tmp, f"Lord of the Mysteries - Chapter {ch}.opus")
                cp = os.path.join(tmp, f"Lord of the Mysteries - Chapter {ch}_cover.webp")
                with open(ap, "wb") as f:
                    f.write(f"opus-{ch}".encode())
                with open(cp, "wb") as f:
                    f.write(f"webp-{ch}".encode())
                bundles.append({
                    "audio_path": ap,
                    "cover_path": cp,
                    "chapter_range": str(ch),
                    "extra_meta": {"chapters": [ch], "duration_sec": 100.0 + ch},
                })

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(hfu, "HfApi", FakeApi), \
                 patch.object(hfu, "hf_hub_download", side_effect=FileNotFoundError("no db")), \
                 patch.object(hfu, "CommitOperationAdd", lambda path_in_repo, path_or_fileobj: ("add", path_in_repo)), \
                 patch("telegram_uploader.send_zip_bundle_to_telegram", side_effect=lambda zip_path, **kw: tg_calls.append((os.path.basename(zip_path), kw)) or True):
                recs = hfu.upload_zip_bundles_to_hf(
                    bundles=bundles,
                    chapters_per_zip=2,
                    repo_id="ausable14/DB",
                    token="hf_dummy",
                    path_in_repo="Lord of the Mysteries",
                    series_title="Lord of the Mysteries",
                    upload_telegram=True,
                    work_dir=tmp,
                )

            self.assertEqual(len(recs), 2)
            self.assertTrue(all(r["role"] == "chapter_zip" for r in recs))
            self.assertEqual([r["chapter_range"] for r in recs], ["1-2", "3"])
            self.assertEqual(len(tg_calls), 2)
            self.assertEqual(tg_calls[0][1]["chapter_range"], "1-2")
            self.assertEqual(tg_calls[0][1]["chapters_count"], 2)
            self.assertEqual(tg_calls[1][1]["chapter_range"], "3")
            self.assertEqual(tg_calls[1][1]["chapters_count"], 1)

    def test_repackage_novel_chapters_on_hf_deletes_loose_blobs_and_preserves_series_covers(self):
        import hf_uploader as hfu

        with tempfile.TemporaryDirectory() as tmp:
            blob_bytes = {}
            old_records = [
                {"id": "cov_s", "role": "series_cover", "original_name": "cover.webp", "path": "Lord of the Mysteries/cover_s.dat"},
                {"id": "pos_s", "role": "series_poster", "original_name": "poster.webp", "path": "Lord of the Mysteries/poster_s.dat"},
            ]
            for ch in (1, 2, 3):
                a_name = f"Lord of the Mysteries - Chapter {ch} - Title {ch}.opus"
                s_name = f"Lord of the Mysteries - Chapter {ch} - Title {ch}_subtitles.srt"
                a_path = f"Lord of the Mysteries/a_{ch}.dat"
                s_path = f"Lord of the Mysteries/s_{ch}.dat"
                blob_bytes[a_path] = f"AUDIO_CH_{ch}_PAYLOAD".encode() * 20
                blob_bytes[s_path] = f"1\n00:00:00,000 --> 00:00:02,000\nCh {ch}\n".encode()
                old_records.append({
                    "id": f"aid_{ch}",
                    "role": "chapter_audio",
                    "original_name": a_name,
                    "path": a_path,
                    "chapters": [ch],
                    "duration_sec": 300.0 + ch,
                })
                old_records.append({
                    "id": f"sid_{ch}",
                    "role": "srt",
                    "original_name": s_name,
                    "path": s_path,
                    "chapters": [ch],
                })

            db_path = os.path.join(tmp, "db.json")
            with open(db_path, "w", encoding="utf-8") as f:
                json.dump(old_records, f)

            uploaded_blobs = {}
            commits = []
            tg_uploads = []

            class FakeApi:
                def __init__(self, token=None):
                    pass
                def list_repo_files(self, **kw):
                    return ["Lord of the Mysteries/db.json", *[r["path"] for r in old_records]]
                def create_commit(self, **kw):
                    ops = kw["operations"]
                    commits.append(ops)
                    for op in ops:
                        if op[0] == "add":
                            src = op[2]
                            if isinstance(src, str) and os.path.exists(src):
                                with open(src, "rb") as sf:
                                    uploaded_blobs[op[1]] = sf.read()
                    return True

            def fake_hf_dl(repo_id=None, filename=None, **_kw):
                if filename in uploaded_blobs:
                    p = os.path.join(tmp, f"dl_{os.path.basename(filename)}_{len(commits)}")
                    with open(p, "wb") as df:
                        df.write(uploaded_blobs[filename])
                    return p
                if filename and filename.endswith("db.json"):
                    return db_path
                p = os.path.join(tmp, f"src_{os.path.basename(filename or 'x')}")
                with open(p, "wb") as df:
                    df.write(blob_bytes[filename])
                return p

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(hfu, "HfApi", FakeApi), \
                 patch.object(hfu, "hf_hub_download", side_effect=fake_hf_dl), \
                 patch.object(hfu, "CommitOperationAdd", lambda path_in_repo, path_or_fileobj: ("add", path_in_repo, path_or_fileobj)), \
                 patch.object(hfu, "CommitOperationDelete", lambda path_in_repo: ("del", path_in_repo)), \
                 patch("telegram_uploader.send_zip_bundle_to_telegram", side_effect=lambda zip_path, **kw: tg_uploads.append(kw) or True):
                res = hfu.repackage_novel_chapters_on_hf(
                    novel_name="Lord of the Mysteries",
                    chapters_per_zip=2,
                    upload_telegram=True,
                    work_dir=os.path.join(tmp, "repack"),
                )

            self.assertEqual(res["chapters_repackaged"], 3)
            self.assertEqual(res["zips_created"], 2)
            self.assertEqual(res["deleted_files"], 6)
            self.assertEqual(len(tg_uploads), 2)

            final_db = json.loads(uploaded_blobs["Lord of the Mysteries/db.json"].decode("utf-8"))
            self.assertEqual(sorted(r["role"] for r in final_db), ["chapter_zip", "chapter_zip", "series_cover", "series_poster"])
            ch1_zip = next(r for r in final_db if r.get("role") == "chapter_zip" and r.get("chapter_range") == "1-2")
            raw_zip1 = uploaded_blobs[ch1_zip["path"]]
            ch1_audio_entry = next(e for e in ch1_zip["entries"] if e["chapter"] == 1 and e["role"] == "chapter_audio")
            self.assertEqual(
                raw_zip1[ch1_audio_entry["offset"] : ch1_audio_entry["offset"] + ch1_audio_entry["length"]],
                blob_bytes["Lord of the Mysteries/a_1.dat"],
            )
            deleted_paths = sorted(op[1] for ops in commits for op in ops if op[0] == "del")
            self.assertEqual(deleted_paths, sorted(blob_bytes.keys()))

    def test_reconstruct_novel_buffers_cross_part_chapters_into_zip_chunks(self):
        import reconstruct_audiobooks as ra

        with tempfile.TemporaryDirectory() as tmp:
            fake_chapters = {
                1: {"number": 1, "title": "Ch1", "text": "One."},
                2: {"number": 2, "title": "Ch2", "text": "Two."},
                3: {"number": 3, "title": "Ch3", "text": "Three."},
            }
            fake_discovered = {
                "audio_items": [
                    {"audio_item": {"name": "001 - Lord of the Mysteries Chapter 1.mp3", "id": "p1"}},
                    {"audio_item": {"name": "002 - Lord of the Mysteries Chapter 2-3.mp3", "id": "p2"}},
                ]
            }
            audit_json = os.path.join(tmp, "audit.json")
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump({
                    "novel": "Lord of the Mysteries",
                    "processed_parts": [
                        {
                            "part": 1,
                            "excluded_spans": [],
                            "chapter_timeline": [{"chapter": 1, "title": "Chapter 1: Ch1", "start": 0.0, "end": 180.0}],
                        },
                        {
                            "part": 2,
                            "excluded_spans": [],
                            "chapter_timeline": [
                                {"chapter": 2, "title": "Chapter 2: Ch2", "start": 0.0, "end": 180.0},
                                {"chapter": 3, "title": "Chapter 3: Ch3", "start": 180.0, "end": 360.0},
                            ],
                        },
                    ],
                }, f)

            batch_calls = []
            single_calls = []

            def fake_dl(_info, out_path, **_kw):
                with open(out_path, "wb") as f:
                    f.write(b"ID3")

            def fake_reencode(_src, _keep, out_opus, **_kw):
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" + b"\x00" * 32)
                return True

            def fake_thumb(**kw):
                with open(kw["output_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            def fake_batch(**kw):
                batch_calls.append(([b["chapter_range"] for b in kw["bundles"]], kw.get("chapters_per_zip"), kw.get("upload_telegram")))
                return [{"role": "chapter_zip", "chapters": [int(b["chapter_range"]) for b in kw["bundles"]]}]

            def fake_single(**kw):
                single_calls.append((kw["chapter_range"], kw.get("package_as_zip")))
                return {"all": [{"role": "chapter_zip", "chapters": [int(kw["chapter_range"])]}]}

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[{"role": "series_cover"}, {"role": "series_poster"}]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", side_effect=lambda p: 360.0 if "002" in os.path.basename(p) else 180.0), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=fake_batch), \
                 patch.object(ra, "upload_bundle_to_hf", side_effect=fake_single):
                ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "work"),
                    from_audit=audit_json,
                    require_cached_audit=True,
                    chapters_per_zip=2,
                    upload_telegram=True,
                )

            self.assertEqual(batch_calls, [(["1", "2"], 2, True)])
            self.assertEqual(single_calls, [("3", True)])

    def test_generate_and_upload_batches_chapters_into_zip_archives(self):
        import generate_and_upload as gau

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = os.path.join(tmp, "chapters")
            os.makedirs(ch_dir, exist_ok=True)
            for idx in (1, 2, 3):
                with open(os.path.join(ch_dir, f"My Novel - Chapter {idx}.txt"), "w", encoding="utf-8") as f:
                    f.write(f"Chapter {idx} body.")

            def fake_synth(input_file, *_args, **_kw):
                base = os.path.splitext(input_file)[0]
                ap = f"{base}.opus"
                with open(ap, "wb") as f:
                    f.write(b"OggS" + os.path.basename(input_file).encode())
                return ap

            def fake_cov(**kw):
                with open(kw["output_jpg_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            zip_upload_calls = []
            moved_files = []

            with patch.object(gau, "load_config", return_value={"chapter_by_chapter": True, "chapters_per_zip": 50, "bitrate": 64, "threads": 1, "speed": 1.0, "format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", return_value=None), \
                 patch.object(gau, "notify_progress", return_value=None), \
                 patch.object(gau, "_resolve_novel_author", return_value="Author"), \
                 patch.object(gau, "upload_zip_bundles_to_hf", side_effect=lambda **kw: zip_upload_calls.append(kw) or [{"role": "chapter_zip"}]), \
                 patch.object(gau, "_move_to_completed", side_effect=lambda fs: moved_files.extend(fs)), \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "hf", "--chapters-per-zip", "2", "--upload-telegram"]):
                gau.main()

            self.assertEqual(len(zip_upload_calls), 1)
            self.assertEqual([b["chapter_range"] for b in zip_upload_calls[0]["bundles"]], ["1", "2", "3"])
            self.assertEqual(zip_upload_calls[0]["chapters_per_zip"], 2)
            self.assertTrue(zip_upload_calls[0]["upload_telegram"])
            self.assertEqual(len(moved_files), 3)

    def test_prune_redundant_single_chapters_on_hf_keeps_longform_and_daily_singles(self):
        import hf_uploader as hfu

        with tempfile.TemporaryDirectory() as tmp:
            old_records = [
                {"id": "cov_s", "role": "series_cover", "original_name": "cover.webp", "path": "Shadow Slave/cover_s.dat"},
                {"id": "pos_s", "role": "series_poster", "original_name": "poster.webp", "path": "Shadow Slave/poster_s.dat"},
                {
                    "id": "lf_1101",
                    "role": "chapter_audio",
                    "original_name": "Shadow Slave - Chapters 1101-1130.opus",
                    "path": "Shadow Slave/lf_1101.dat",
                    "chapters": list(range(1101, 1131)),
                    "uploaded_at": "2026-12-04T03:51:55.782657Z",
                },
                {
                    "id": "lf_1691",
                    "role": "chapter_audio",
                    "original_name": "Shadow Slave - Chapters 1691-1760.opus",
                    "path": "Shadow Slave/lf_1691.dat",
                    "chapters": list(range(1691, 1761)),
                    "uploaded_at": "2026-11-30T10:00:00Z",
                },
                {
                    "id": "daily_3261",
                    "role": "chapter_audio",
                    "original_name": "Shadow Slave - Chapter 3261 - Good Tea.opus",
                    "path": "Shadow Slave/daily_3261.dat",
                    "chapters": [3261],
                    "uploaded_at": "2026-12-04T12:52:17.227633Z",
                },
                {
                    "id": "daily_3261_cov",
                    "role": "thumbnail",
                    "original_name": "Shadow Slave - Chapter 3261 - Good Tea_cover.webp",
                    "path": "Shadow Slave/daily_3261_cov.dat",
                    "chapters": [3261],
                    "uploaded_at": "2026-12-04T12:52:17.227633Z",
                },
            ]
            for ch in (1724, 1725):
                stem = f"Shadow Slave - Chapter {ch} - Dup {ch}"
                companions = [
                    ("chapter_audio", f"{stem}.opus", [ch]),
                    ("cover", f"{stem}_cover.webp", None),
                    ("srt", f"{stem}_subtitles.srt", None),
                    ("lrc", f"{stem}_subtitles.lrc", None),
                    ("subtitles", f"{stem}_subtitles.json", None),
                    ("timeline", f"{stem}_timeline.json", None),
                ]
                for role, fname, chs in companions:
                    old_records.append({
                        "id": f"dup_{ch}_{role}",
                        "role": role,
                        "original_name": fname,
                        "path": f"Shadow Slave/dup_{ch}_{role}.dat",
                        "chapters": chs,
                        "uploaded_at": "2026-12-04T18:20:00Z",
                    })

            db_path = os.path.join(tmp, "db.json")
            with open(db_path, "w", encoding="utf-8") as f:
                json.dump(old_records, f)

            uploaded_blobs = {}
            commits = []

            class FakeApi:
                def __init__(self, token=None):
                    pass
                def list_repo_files(self, **kw):
                    return ["Shadow Slave/db.json", *[r["path"] for r in old_records]]
                def create_commit(self, **kw):
                    ops = kw["operations"]
                    commits.append(ops)
                    for op in ops:
                        if op[0] == "add":
                            src = op[2]
                            if isinstance(src, str) and os.path.exists(src):
                                with open(src, "rb") as sf:
                                    uploaded_blobs[op[1]] = sf.read()
                    return True

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(hfu, "HfApi", FakeApi), \
                 patch.object(hfu, "hf_hub_download", return_value=db_path), \
                 patch.object(hfu, "CommitOperationAdd", lambda path_in_repo, path_or_fileobj: ("add", path_in_repo, path_or_fileobj)), \
                 patch.object(hfu, "CommitOperationDelete", lambda path_in_repo: ("del", path_in_repo)):
                res = hfu.prune_redundant_single_chapters_on_hf(
                    novel_name="Shadow Slave",
                    uploaded_date="2026-12-04",
                )

            self.assertEqual(res["dropped_chapters"], [1724, 1725])
            self.assertEqual(res["removed_records"], 12)
            self.assertEqual(res["kept_records"], 6)
            self.assertEqual(res["deleted_files"], 12)
            self.assertFalse(res["dry_run"])

            final_db = json.loads(uploaded_blobs["Shadow Slave/db.json"].decode("utf-8"))
            self.assertEqual(len(final_db), 6)
            kept_names = {r["original_name"] for r in final_db}
            self.assertIn("Shadow Slave - Chapters 1101-1130.opus", kept_names)
            self.assertIn("Shadow Slave - Chapters 1691-1760.opus", kept_names)
            self.assertIn("Shadow Slave - Chapter 3261 - Good Tea.opus", kept_names)
            self.assertIn("cover.webp", kept_names)
            self.assertIn("poster.webp", kept_names)
            deleted_paths = sorted(op[1] for ops in commits for op in ops if op[0] == "del")
            self.assertEqual(len(deleted_paths), 12)
            self.assertTrue(all("dup_172" in p for p in deleted_paths))

    def test_reconstruct_novel_skips_longform_covered_chapters_without_force(self):
        import reconstruct_audiobooks as ra

        with tempfile.TemporaryDirectory() as tmp:
            fake_chapters = {
                1691: {"number": 1691, "title": "Ch1691", "text": "One."},
                1692: {"number": 1692, "title": "Ch1692", "text": "Two."},
            }
            fake_discovered = {
                "audio_items": [
                    {"audio_item": {"name": "001 - Shadow Slave Chapters 1691-1692.mp3", "id": "p1"}},
                ]
            }
            audit_json = os.path.join(tmp, "audit.json")
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump({
                    "novel": "Shadow Slave",
                    "processed_parts": [
                        {
                            "part": 1,
                            "excluded_spans": [],
                            "chapter_timeline": [
                                {"chapter": 1691, "title": "Chapter 1691: Ch1691", "start": 0.0, "end": 180.0},
                                {"chapter": 1692, "title": "Chapter 1692: Ch1692", "start": 180.0, "end": 360.0},
                            ],
                        },
                    ],
                }, f)

            hf_records = [
                {
                    "role": "chapter_audio",
                    "original_name": "Shadow Slave - Chapters 1691-1760.opus",
                    "chapters": list(range(1691, 1761)),
                },
                {"role": "series_cover"},
                {"role": "series_poster"},
            ]

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=hf_records), \
                 patch.object(ra, "_stream_download_with_retry") as mock_dl, \
                 patch.object(ra, "upload_bundles_batch_to_hf") as mock_batch, \
                 patch.object(ra, "upload_bundle_to_hf") as mock_single:
                ra.reconstruct_novel(
                    novel_name="Shadow Slave",
                    work_dir=os.path.join(tmp, "work"),
                    from_audit=audit_json,
                    require_cached_audit=True,
                    chapters_per_zip=50,
                    upload_telegram=True,
                )

            mock_dl.assert_not_called()
            mock_batch.assert_not_called()
            mock_single.assert_not_called()

    def test_reconstruct_novel_solo_single_chapter_uploads_directly_without_zip(self):
        import reconstruct_audiobooks as ra

        with tempfile.TemporaryDirectory() as tmp:
            fake_chapters = {1: {"number": 1, "title": "Ch1", "text": "Only one."}}
            fake_discovered = {
                "audio_items": [
                    {"audio_item": {"name": "001 - Shadow Slave Chapter 1.mp3", "id": "p1"}},
                ]
            }
            audit_json = os.path.join(tmp, "audit.json")
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump({
                    "novel": "Shadow Slave",
                    "processed_parts": [
                        {
                            "part": 1,
                            "excluded_spans": [],
                            "chapter_timeline": [{"chapter": 1, "title": "Chapter 1: Ch1", "start": 0.0, "end": 180.0}],
                        },
                    ],
                }, f)

            batch_calls = []
            single_calls = []
            tg_single_calls = []

            def fake_dl(_info, out_path, **_kw):
                with open(out_path, "wb") as f:
                    f.write(b"ID3")

            def fake_reencode(_src, _keep, out_opus, **_kw):
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" + b"\x00" * 32)
                return True

            def fake_thumb(**kw):
                with open(kw["output_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[{"role": "series_cover"}, {"role": "series_poster"}]), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=180.0), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=lambda **kw: batch_calls.append(kw) or []), \
                 patch.object(ra, "upload_bundle_to_hf", side_effect=lambda **kw: single_calls.append((kw["chapter_range"], kw.get("package_as_zip"), kw.get("upload_telegram"))) or {"all": [{"role": "chapter_audio"}]}), \
                 patch("telegram_uploader.send_audio_bundle", side_effect=lambda **kw: tg_single_calls.append(kw) or True):
                ra.reconstruct_novel(
                    novel_name="Shadow Slave",
                    work_dir=os.path.join(tmp, "work"),
                    from_audit=audit_json,
                    require_cached_audit=True,
                    chapters_per_zip=50,
                    upload_telegram=True,
                )

            self.assertEqual(batch_calls, [])
            self.assertEqual(single_calls, [("1", False, None)])
            self.assertEqual(len(tg_single_calls), 1)

    def test_generate_and_upload_solo_single_chapter_vs_multi_chapter_zip(self):
        import generate_and_upload as gau

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = os.path.join(tmp, "chapters")
            os.makedirs(ch_dir, exist_ok=True)
            with open(os.path.join(ch_dir, "My Novel - Chapter 1.txt"), "w", encoding="utf-8") as f:
                f.write("Solo chapter body.")

            def fake_synth(input_file, *_args, **_kw):
                base = os.path.splitext(input_file)[0]
                ap = f"{base}.opus"
                with open(ap, "wb") as f:
                    f.write(b"OggS" + os.path.basename(input_file).encode())
                return ap

            def fake_cov(**kw):
                with open(kw["output_jpg_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            dispatch_calls = []
            moved_files = []

            with patch.object(gau, "load_config", return_value={"chapter_by_chapter": True, "chapters_per_zip": 50, "bitrate": 64, "threads": 1, "speed": 1.0, "format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", return_value=None), \
                 patch.object(gau, "notify_progress", return_value=None), \
                 patch.object(gau, "_resolve_novel_author", return_value="Author"), \
                 patch.object(gau, "upload_zip_bundles_to_hf") as mock_zip_upload, \
                 patch.object(gau, "dispatch_upload", side_effect=lambda *a, **kw: dispatch_calls.append((a, kw)) or True), \
                 patch.object(gau, "_move_to_completed", side_effect=lambda fs: moved_files.extend(fs)), \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "hf", "--chapters-per-zip", "50", "--upload-telegram"]):
                gau.main()

            mock_zip_upload.assert_not_called()
            self.assertEqual(len(dispatch_calls), 1)
            self.assertEqual(len(moved_files), 1)


class TestShadowSlaveRentryAutoPipeline(unittest.TestCase):
    def test_parse_rentry_chapter_html_handles_published_and_placeholder(self):
        import rentry_shadow_slave as rss

        story_paras = "\n".join(
            f"<p>Paragraph {i}: Sunny and Noctis discussed the War Realm across a dozen long sentences in deep detail.</p>"
            for i in range(1, 12)
        )
        live_html = f"""
        <html><head><title>3262 Faces of War</title></head><body>
          <article><div>
            <p><a href="https://rentry.co/3261ss">3261 Good Tea</a></p>
            <h2 id="3262-faces-of-war">3262 Faces of War<a class="headerlink" href="#3262-faces-of-war"> </a></h2>
            {story_paras}
            <p><a href="https://rentry.co/3263ss">3263ss</a></p>
          </div></article>
        </body></html>
        """
        parsed = rss.parse_rentry_chapter_html(live_html, expected_chapter=3262)
        self.assertTrue(parsed["published"])
        self.assertEqual(parsed["chapter"], 3262)
        self.assertEqual(parsed["title"], "Faces of War")
        self.assertEqual(parsed["header_line"], "Chapter - 3262 - Faces of War")
        self.assertEqual(parsed["prev_slug"], "3261ss")
        self.assertEqual(parsed["next_slug"], "3263ss")
        self.assertEqual(len(parsed["paragraphs"]), 11)
        self.assertTrue(parsed["formatted_text"].startswith("Chapter - 3262 - Faces of War\n\nParagraph 1:"))
        self.assertNotIn("3261 Good Tea", parsed["formatted_text"])
        self.assertNotIn("3263ss", parsed["formatted_text"])

        placeholder_html = """
        <html><head><title>3263</title></head><body>
          <article><div>
            <p><a href="https://rentry.co/3262ss">3262ss</a></p>
            <h1 id="3263">3263<a class="headerlink" href="#3263"> </a></h1>
            <p><a href="https://rentry.co/3264ss">3264ss</a></p>
          </div></article>
        </body></html>
        """
        ph = rss.parse_rentry_chapter_html(placeholder_html, expected_chapter=3263)
        self.assertFalse(ph["published"])
        self.assertEqual(ph["chapter"], 3263)
        self.assertEqual(ph["word_count"], 0)
        self.assertEqual(ph["formatted_text"], "")

    def test_fetch_shadow_slave_metadata_and_collect_chapters(self):
        import rentry_shadow_slave as rss

        story_3263 = "\n".join(
            f"<p>Shadow Slave line {i}: Sunny crossed the ash plains beneath the crimson sky with steady resolve.</p>"
            for i in range(1, 10)
        )
        html_3263 = f"""
        <html><head><title>3263 The Fourth Step</title></head><body>
          <article><div>
            <p><a href="https://rentry.co/3262ss">3262 Faces of War</a></p>
            <h2>3263 The Fourth Step</h2>
            {story_3263}
            <p><a href="https://rentry.co/3264ss">3264ss</a></p>
          </div></article>
        </body></html>
        """
        html_3264 = """
        <html><head><title>3264</title></head><body>
          <article><div>
            <p><a href="https://rentry.co/3263ss">3263ss</a></p>
            <h1>3264</h1>
            <p><a href="https://rentry.co/3265ss">3265ss</a></p>
          </div></article>
        </body></html>
        """
        meta_json = json.dumps({
            "folder": "Metadata",
            "items": [
                {"id": "c1", "name": "cover.jpg", "download": "https://gd/cover.jpg"},
                {"id": "i1", "name": "novelInfo.txt", "download": "https://gd/novelInfo.txt"},
                {"id": "f1", "name": "Shadow Slave.otf", "download": "https://gd/Shadow%20Slave.otf"},
                {"id": "t1", "name": "thumb_bg.png", "download": "https://gd/thumb_bg.png"},
            ],
        }).encode("utf-8")

        def fake_get(url, timeout=20):
            if url == rss.SHADOW_SLAVE_METADATA_URL:
                return 200, meta_json
            if url == "https://gd/cover.jpg":
                return 200, b"JPG_BYTES"
            if url == "https://gd/novelInfo.txt":
                return 200, b"Series: Shadow Slave\nAuthor: Guiltythree\n"
            if url == "https://gd/Shadow%20Slave.otf":
                return 200, b"OTF_FONT_BYTES"
            if url == "https://gd/thumb_bg.png":
                return 200, b"PNG_BG_BYTES"
            if url.endswith("/3263ss"):
                return 200, html_3263.encode("utf-8")
            if url.endswith("/3264ss"):
                return 200, html_3264.encode("utf-8")
            return 404, b""

        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = os.path.join(tmp, "novel")
            fonts_dir = os.path.join(tmp, "fonts")
            ch_dir = os.path.join(tmp, "chapters")
            orig_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.object(rss, "_http_get_bytes", side_effect=fake_get):
                    dl = rss.fetch_shadow_slave_metadata(novel_dir=novel_dir, fonts_dir=fonts_dir)
                    res = rss.collect_rentry_chapters(
                        out_dir=ch_dir,
                        covered_chapters={3261, 3262},
                    )
            finally:
                os.chdir(orig_cwd)

            self.assertTrue(os.path.exists(os.path.join(novel_dir, "Shadow Slave_cover.jpg")))
            self.assertTrue(os.path.exists(os.path.join(novel_dir, "Shadow Slave_info.txt")))
            self.assertTrue(os.path.exists(os.path.join(novel_dir, "Shadow Slave_thumb_bg.png")))
            self.assertTrue(os.path.exists(os.path.join(fonts_dir, "Shadow Slave.otf")))
            self.assertEqual(len(dl["font"]), 2)
            self.assertEqual(res["saved_chapters"], [3263])
            self.assertEqual(len(res["saved_files"]), 1)
            self.assertEqual(os.path.basename(res["saved_files"][0]), "Shadow Slave - Chapter 3263 - The Fourth Step.txt")
            with open(res["saved_files"][0], "r", encoding="utf-8") as cf:
                content = cf.read()
            self.assertTrue(content.startswith("Chapter - 3263 - The Fourth Step\n\n"))

    def test_rentry_shadow_slave_main_runs_generator_and_sync_when_published(self):
        import rentry_shadow_slave as rss

        story_3263 = "\n".join(
            f"<p>Shadow Slave sentence {i}: Ancient runes awakened in the dark obsidian hall without warning.</p>"
            for i in range(1, 10)
        )
        html_3263 = f"<html><head><title>3263 New Dawn</title></head><body><article><h2>3263 New Dawn</h2>{story_3263}</article></body></html>"
        sub_calls = []

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = os.path.join(tmp, "chapters")
            with patch.dict(os.environ, {"NOVELS_STREAM_API_KEY": "ns_test"}), \
                 patch.object(rss, "get_hf_covered_chapters", return_value={3262}), \
                 patch.object(rss, "fetch_shadow_slave_metadata", return_value={}), \
                 patch.object(rss, "fetch_rentry_chapter", side_effect=lambda slug, **_kw: (
                     ("https://rentry.org/3263ss", rss.parse_rentry_chapter_html(html_3263, 3263))
                     if slug == "3263ss"
                     else ("https://rentry.org/3264ss", {"published": False, "word_count": 0})
                 )), \
                 patch.object(rss.subprocess, "run", side_effect=lambda cmd, **_kw: sub_calls.append(cmd)), \
                 patch.object(sys, "argv", ["rentry_shadow_slave.py", "--chapters-dir", ch_dir, "--upload-target", "hf", "--upload-telegram"]):
                rss.main()

            self.assertEqual(len(sub_calls), 2)
            self.assertIn("generate_and_upload.py", sub_calls[0][2])
            self.assertIn("--series-title", sub_calls[0])
            self.assertIn("Shadow Slave", sub_calls[0])
            self.assertIn("--no-sync", sub_calls[0])
            self.assertIn("--upload-telegram", sub_calls[0])
            self.assertIn("trigger_novels_stream_sync.py", sub_calls[1][2])
            self.assertIn("shadow-slave", sub_calls[1])
            self.assertIn("new_chapter_detect", sub_calls[1])

    def test_rentry_shadow_slave_ignores_demo_and_status_hf_records(self):
        import rentry_shadow_slave as rss

        db_records = [
            {"role": "chapter_audio", "original_name": "Shadow Slave - Chapter 3262 - Faces of War.opus", "chapters": [3262]},
            {"role": "chapter_audio", "original_name": "Shadow Slave - Chapter 8887_ status.opus", "chapters": []},
            {"role": "chapter_audio", "original_name": "Shadow Slave - Chapter 8888_ status.opus", "chapters": []},
            {"role": "chapter_audio", "original_name": "Shadow Slave - Chapter 9999_ DEMO.opus", "chapters": []},
        ]
        raw = json.dumps(db_records).encode("utf-8")
        with patch.object(rss, "_http_get_bytes", return_value=(200, raw)):
            covered = rss.get_hf_covered_chapters(repo_id="ausable14/DB")

        self.assertEqual(covered, {3262})
        self.assertEqual(rss.resolve_next_chapter(covered), 3263)
        self.assertEqual(rss.resolve_next_chapter({3262, 3263}), 3264)

    def test_generate_and_upload_single_chapter_hf_auto_syncs_novels_stream(self):
        import generate_and_upload as gau

        with tempfile.TemporaryDirectory() as tmp:
            ch_dir = os.path.join(tmp, "chapters")
            os.makedirs(ch_dir, exist_ok=True)
            ch_file = os.path.join(ch_dir, "Shadow Slave - Chapter 3262 - Faces of War.txt")
            with open(ch_file, "w", encoding="utf-8") as f:
                f.write("Chapter - 3262 - Faces of War\n\nSunny smiled in the shadows.")

            def fake_synth(input_file, threads, speed, target_format, extra_flags=None):
                out_aud = os.path.join(tmp, "Shadow Slave - Chapter 3262 - Faces of War.opus")
                with open(out_aud, "wb") as af:
                    af.write(b"OggS" + b"\x00" * 2048)
                return out_aud

            def fake_cov(**kw):
                with open(kw["output_jpg_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            sync_calls = []

            def fake_run(cmd, check=False, **_kw):
                sync_calls.append(cmd)
                res = MagicMock()
                res.returncode = 0
                return res

            with patch.dict(os.environ, {"NOVELS_STREAM_API_KEY": "ns_test_key"}, clear=False), \
                 patch.object(gau, "load_config", return_value={"chapter_by_chapter": True, "chapters_per_zip": 50, "bitrate": 64, "threads": 1, "speed": 1.0, "format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", return_value=None), \
                 patch.object(gau, "notify_progress", return_value=None), \
                 patch.object(gau, "_resolve_novel_author", return_value="Guiltythree"), \
                 patch.object(gau, "dispatch_upload", return_value=True), \
                 patch.object(gau, "_move_to_completed", return_value=None), \
                 patch("trigger_novels_stream_sync.subprocess.run", side_effect=fake_run), \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "hf", "--chapters-per-zip", "50"]):
                gau.main()

            self.assertEqual(len(sync_calls), 1)
            cmd = sync_calls[0]
            self.assertIn("trigger_novels_stream_sync.py", cmd[2])
            self.assertIn("--novels", cmd)
            self.assertIn("shadow-slave", cmd)
            self.assertIn("new_chapter_detect", cmd)
            self.assertIn("--per-novel", cmd)
            self.assertIn("--split-operations", cmd)
            self.assertIn("--sync-fallback", cmd)

            # Verify --no-sync suppresses the post-upload sync hook
            sync_calls.clear()
            with patch.dict(os.environ, {"NOVELS_STREAM_API_KEY": "ns_test_key"}, clear=False), \
                 patch.object(gau, "load_config", return_value={"chapter_by_chapter": True, "chapters_per_zip": 50, "bitrate": 64, "threads": 1, "speed": 1.0, "format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", return_value=None), \
                 patch.object(gau, "notify_progress", return_value=None), \
                 patch.object(gau, "_resolve_novel_author", return_value="Guiltythree"), \
                 patch.object(gau, "dispatch_upload", return_value=True), \
                 patch.object(gau, "_move_to_completed", return_value=None), \
                 patch("trigger_novels_stream_sync.subprocess.run", side_effect=fake_run), \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "hf", "--no-sync"]):
                gau.main()

            self.assertEqual(len(sync_calls), 0)

    def test_trigger_kaggle_injects_novels_stream_sync_env(self):
        import trigger_kaggle as tk

        pushed_nbs = []

        def fake_kaggle_run(cmd, **_kw):
            if cmd[:3] == ["kaggle", "kernels", "push"]:
                kdir = cmd[4]
                for fn in os.listdir(kdir):
                    if fn.endswith(".ipynb"):
                        with open(os.path.join(kdir, fn), "r", encoding="utf-8") as f:
                            pushed_nbs.append(json.load(f))
            res = MagicMock()
            res.returncode = 0
            res.stdout = "https://www.kaggle.com/code/mlitus/audio-mega-audiobook-pipeline"
            res.stderr = ""
            return res

        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"chapter_by_chapter": True}, f)
            with open(os.path.join(tmp, "state.json"), "w", encoding="utf-8") as f:
                json.dump({"novels": {}}, f)

            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                with patch.dict(os.environ, {"NOVELS_STREAM_API_KEY": "ns_kaggle_key", "HF_TOKEN": "hf_tok"}, clear=False), \
                     patch.object(tk.subprocess, "run", side_effect=fake_kaggle_run), \
                     patch.object(sys, "argv", ["trigger_kaggle.py", "--novel", "Shadow Slave", "--chapters", "3263", "--upload-target", "hf"]):
                    tk.main()
            finally:
                os.chdir(old_cwd)

        self.assertEqual(len(pushed_nbs), 1)
        for cell in pushed_nbs[0]["cells"]:
            if cell.get("cell_type") == "code":
                code = "\n".join(line for line in "".join(cell.get("source", [])).splitlines() if not line.lstrip().startswith("!"))
                compile(code, "<kaggle_cell>", "exec")
        all_src = "\n".join("".join(cell.get("source", [])) for cell in pushed_nbs[0]["cells"])
        self.assertIn('os.environ["NOVELS_STREAM_API_KEY"] = "ns_kaggle_key"', all_src)
        self.assertIn("TRIGGER_SYNC = True", all_src)

    def test_reconstruct_novel_missing_chapters_skip_vs_generate_tts(self):
        import shutil
        import reconstruct_audiobooks as ra

        fake_chapters = {}
        for ch in range(1, 7):
            txt = " ".join(f"klein chapter{ch} word{i}" for i in range(42))
            fake_chapters[ch] = {
                "number": ch,
                "title": f"Chapter {ch} - Title {ch}",
                "body_text": txt,
                "sentences_display": [f"Chapter {ch} - Title {ch}", txt],
                "tokens": ra._norm_tokens(txt),
                "opening_tokens": ra._norm_tokens(txt)[:24],
            }

        fake_discovered = {
            "audio_items": [
                {"audio_item": {"id": "p1", "name": "001 - Lord of the Mysteries chapter 1-2.mp3", "size": 0, "download": "https://dl.example/p1.mp3"}},
                {"audio_item": {"id": "p2", "name": "002 - Lord of the Mysteries chapter 4-5.mp3", "size": 0, "download": "https://dl.example/p2.mp3"}},
            ]
        }
        # Chapter 3 (between P1 & P2) and Chapter 6 (trailing) are absent from cached audio
        cached_doc = {
            "novel": "Lord of the Mysteries",
            "processed_parts": [
                {"part": 1, "chapter_timeline": [{"chapter": 1, "start": 0.0, "end": 60.0}, {"chapter": 2, "start": 60.0, "end": 120.0}], "excluded_spans": []},
                {"part": 2, "chapter_timeline": [{"chapter": 4, "start": 0.0, "end": 60.0}, {"chapter": 5, "start": 60.0, "end": 120.0}], "excluded_spans": []},
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            audit_json = os.path.join(tmp, "cached.json")
            with open(audit_json, "w", encoding="utf-8") as f:
                json.dump(cached_doc, f)
            src_mp3 = os.path.join(tmp, "sample.mp3")
            with open(src_mp3, "wb") as f:
                f.write(b"\xff\xfb\x90\x00" * 512)

            def fake_dl(url, dest_path, expected_size=None, retries=4):
                shutil.copy2(src_mp3, dest_path)

            def fake_reencode(s_mp3, keeps, out_opus, **kw):
                with open(out_opus, "wb") as f:
                    f.write(b"OggS" * 512)
                return True

            def fake_thumb(**kw):
                with open(kw["output_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            def fake_synth(*, novel_name, ch_num, ch_data, out_dir):
                os.makedirs(out_dir, exist_ok=True)
                op = os.path.join(out_dir, f"tts_{ch_num}.opus")
                cov = os.path.join(out_dir, f"tts_{ch_num}_cover.webp")
                with open(op, "wb") as f:
                    f.write(b"OggS" * 256)
                with open(cov, "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return {
                    "audio_path": op,
                    "cover_path": cov,
                    "subtitles_path": None,
                    "timeline_path": None,
                    "srt_path": None,
                    "lrc_path": None,
                    "chapter_range": str(ch_num),
                    "series_title": novel_name,
                    "extra_meta": {"chapters": [ch_num], "duration_sec": 75.0},
                }

            # 1) skip mode: uploads [1, 2, 4, 5], records [3, 6] as skipped
            skip_batches = []
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "generate_series_assets_bundle", return_value={}), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=120.0), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=lambda *, bundles, **kw: skip_batches.append([int(b["chapter_range"]) for b in bundles]) or []):
                rep_skip = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "w_skip"),
                    from_audit=audit_json,
                    chapters_filter="1-6",
                    require_cached_audit=True,
                    chapters_per_zip=50,
                    missing_chapters_mode="skip",
                )
            self.assertEqual(skip_batches, [[1, 2, 4, 5]])
            self.assertEqual(rep_skip["missed_chapters"], [3, 6])
            self.assertEqual(rep_skip["skipped_missing_chapters"], [3, 6])
            self.assertEqual(rep_skip["generated_chapters"], [])

            # 2) generate mode: synthesizes [3, 6] via TTS in chronological order alongside [1, 2, 4, 5]
            gen_batches = []
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy"}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "generate_series_assets_bundle", return_value={}), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=120.0), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "_synthesize_missing_chapter_bundle", side_effect=fake_synth), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=lambda *, bundles, **kw: gen_batches.append([int(b["chapter_range"]) for b in bundles]) or []):
                rep_gen = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "w_gen"),
                    from_audit=audit_json,
                    chapters_filter="1-6",
                    require_cached_audit=True,
                    chapters_per_zip=50,
                    missing_chapters_mode="generate",
                )
            self.assertEqual(gen_batches, [[1, 2, 3, 4, 5, 6]])
            self.assertEqual(rep_gen["missed_chapters"], [3, 6])
            self.assertEqual(rep_gen["generated_chapters"], [3, 6])
            self.assertEqual(rep_gen["skipped_missing_chapters"], [])

            # 3) generate mode gracefully skips when FISH_AUDIO_API_KEY is absent
            nofish_batches = []
            with patch.dict(os.environ, {"HF_TOKEN": "hf_dummy", "FISH_AUDIO_API_KEY": ""}, clear=False), \
                 patch.object(ra, "load_config", return_value={"api_key": "", "chapters_per_zip": 50}), \
                 patch.object(ra, "load_all_novel_chapters", return_value=(fake_chapters, fake_discovered)), \
                 patch.object(ra, "ensure_novel_assets", return_value={}), \
                 patch.object(ra, "ensure_novel_font", return_value=None), \
                 patch.object(ra, "fetch_hf_db_records", return_value=[]), \
                 patch.object(ra, "generate_series_assets_bundle", return_value={}), \
                 patch.object(ra, "_stream_download_with_retry", side_effect=fake_dl), \
                 patch.object(ra, "get_audio_duration", return_value=120.0), \
                 patch.object(ra, "_reencode_keep_intervals_to_opus", side_effect=fake_reencode), \
                 patch.object(ra, "generate_chapter_thumbnail", side_effect=fake_thumb), \
                 patch.object(ra, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ra, "embed_cover_in_audio", return_value=True), \
                 patch.object(ra, "upload_bundles_batch_to_hf", side_effect=lambda *, bundles, **kw: nofish_batches.append([int(b["chapter_range"]) for b in bundles]) or []):
                rep_nofish = ra.reconstruct_novel(
                    novel_name="Lord of the Mysteries",
                    work_dir=os.path.join(tmp, "w_nofish"),
                    from_audit=audit_json,
                    chapters_filter="1-6",
                    require_cached_audit=True,
                    chapters_per_zip=50,
                    missing_chapters_mode="generate",
                )
            self.assertEqual(nofish_batches, [[1, 2, 4, 5]])
            self.assertEqual(rep_nofish["generated_chapters"], [])
            self.assertEqual(rep_nofish["skipped_missing_chapters"], [3, 6])

    def test_audiobook_generator_plain_txt_resolves_series_and_chapter_number(self):
        import audiobook_generator as ag
        import cover_generator as cg

        # Plain filename with series & chapter number, no ComicInfo.xml and no SERIES_TITLE env
        with patch.dict(os.environ, {"SERIES_TITLE": ""}, clear=False):
            m1 = ag.resolve_chapter_metadata(
                {},
                file_title="Shadow Slave - Chapter 3263 - Fallen Tyrant",
                input_path="/tmp/chapters/Shadow Slave - Chapter 3263 - Fallen Tyrant.txt",
            )
        self.assertEqual(m1["series"], "Shadow Slave")
        self.assertEqual(m1["number"], "3263")
        self.assertEqual(m1["title"], "Chapter 3263 - Fallen Tyrant")
        self.assertEqual(cg.extract_episode_subtitle(m1["title"]), "Fallen Tyrant")

        # Heading using "Chapter - N - Title" hyphen syntax with SERIES_TITLE env override
        m2 = ag.resolve_chapter_metadata(
            {},
            file_title="Chapter - 3263 - Fallen Tyrant",
            input_path="/tmp/Shadow Slave - Chapter 3263 - Fallen Tyrant.txt",
            series_env="Shadow Slave",
        )
        self.assertEqual(m2["series"], "Shadow Slave")
        self.assertEqual(m2["number"], "3263")
        self.assertEqual(cg.extract_episode_subtitle(m2["title"]), "Fallen Tyrant")

        # ComicInfo.xml metadata takes precedence
        m3 = ag.resolve_chapter_metadata(
            {"series": "Lord of the Mysteries", "title": "The Demoness of Pleasure", "writer": "Cuttlefish", "number": "200"},
            file_title="Ignored",
            input_path="/tmp/ignored.zip",
        )
        self.assertEqual(m3, {
            "series": "Lord of the Mysteries",
            "title": "The Demoness of Pleasure",
            "writer": "Cuttlefish",
            "number": "200",
        })

        # End-to-end audiobook_generator.main() passes 3263 & Shadow Slave (never "1" / "Audiobook")
        with tempfile.TemporaryDirectory() as tmp:
            txt_path = os.path.join(tmp, "Shadow Slave - Chapter 3263 - Fallen Tyrant.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("Chapter - 3263 - Fallen Tyrant\n\nSunny stepped calmly into the swirling mist.")
            out_opus = os.path.join(tmp, "out.opus")

            cov_calls = []

            def fake_cov(**kw):
                cov_calls.append(kw)
                with open(kw["output_jpg_path"], "wb") as cf:
                    cf.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            def fake_subproc(cmd, **_kw):
                out_f = cmd[-1]
                if out_f.endswith(".opus"):
                    with open(out_f, "wb") as af:
                        af.write(b"OggS" + b"\x00" * 128)
                res = MagicMock()
                res.returncode = 0
                res.stderr = ""
                return res

            with patch.dict(os.environ, {"SERIES_TITLE": ""}, clear=False), \
                 patch.object(ag, "load_config", return_value={"format": "opus", "bitrate": 64, "threads": 1, "speed": 1.0, "model": "s2.1-pro-free", "latency": "balanced", "max_words_per_chunk": 100, "expressions": False, "voice_id": "v1", "api_key": "k_test"}), \
                 patch.object(ag, "check_ffmpeg", return_value=True), \
                 patch("novel_info_manager.get_novel_info", return_value={"author": "Guiltythree"}), \
                 patch.object(ag, "call_tts_api", return_value=b"OggS" + b"\x00" * 128), \
                 patch.object(ag, "get_audio_duration", return_value=5.0), \
                 patch.object(ag, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(ag.subprocess, "run", side_effect=fake_subproc), \
                 patch.object(ag, "embed_chapters_into_audio", return_value=True), \
                 patch.object(ag, "embed_cover_in_audio", return_value=True), \
                 patch.object(sys, "argv", ["audiobook_generator.py", "-i", txt_path, "-o", out_opus, "-k", "k_test", "-t", "1"]):
                ag.main()

            self.assertEqual(len(cov_calls), 1)
            self.assertEqual(cov_calls[0]["series_title"], "Shadow Slave")
            self.assertEqual(cov_calls[0]["chapter_number"], "3263")
            self.assertEqual(cov_calls[0]["chapter_title"], "Chapter 3263 - Fallen Tyrant")
            self.assertEqual(cov_calls[0]["author"], "Guiltythree")

    def test_process_single_chapter_regenerates_stale_cover_and_parse_filter(self):
        import cover_generator as cg
        import generate_and_upload as gau

        self.assertEqual(cg._parse_chapter_filter("3263"), {"3263"})
        self.assertEqual(cg._parse_chapter_filter("3260-3262, 3265"), {"3260", "3261", "3262", "3260-3262", "3265"})

        with tempfile.TemporaryDirectory() as tmp:
            ch_file = os.path.join(tmp, "Shadow Slave - Chapter 3263 - Fallen Tyrant.txt")
            with open(ch_file, "w", encoding="utf-8") as f:
                f.write("Chapter - 3263 - Fallen Tyrant\n\nSunny smiled.")

            base = os.path.splitext(ch_file)[0]
            stale_cov = f"{base}_cover.webp"

            def fake_synth(input_file, *_args, **_kw):
                ap = f"{os.path.splitext(input_file)[0]}.opus"
                with open(ap, "wb") as f:
                    f.write(b"OggS" + b"\x00" * 512)
                # Simulate an existing/stale cover already sitting beside the opus
                with open(stale_cov, "wb") as cf:
                    cf.write(b"STALE_CHAPTER_1_COVER")
                return ap

            cov_calls = []

            def fake_cov(**kw):
                cov_calls.append(kw)
                with open(kw["output_jpg_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00FRESH_3263")
                return True

            with patch.object(gau, "load_config", return_value={"format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_find_existing_chapter_audio", return_value=None), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", return_value=None), \
                 patch.object(gau, "notify_progress", return_value=None), \
                 patch.object(gau, "_resolve_novel_author", return_value="Guiltythree"), \
                 patch.object(gau, "dispatch_upload", return_value=True) as mock_disp:
                ok = gau.process_single_chapter(ch_file, threads=1, speed=1.0, upload_target="hf")

            self.assertTrue(ok)
            self.assertEqual(mock_disp.call_args.kwargs["extra_meta"]["duration_sec"], 42.0)
            self.assertEqual(mock_disp.call_args.kwargs["extra_meta"]["chapters"], [3263])
            self.assertEqual(len(cov_calls), 1)
            self.assertEqual(cov_calls[0]["chapter_number"], "3263")
            self.assertEqual(cov_calls[0]["series_title"], "Shadow Slave")
            with open(stale_cov, "rb") as cf:
                self.assertIn(b"FRESH_3263", cf.read())

    def test_exclusive_novel_font_used_across_all_cover_labels_and_rotate_delete(self):
        import cover_generator as cg
        from PIL import Image, ImageFont

        ss_font = cg.resolve_novel_font_path("Shadow Slave")
        self.assertTrue(ss_font and ss_font.endswith("Shadow Slave.otf"))

        # Exclusive font must be selected for display, serif headers/titles, AND subtitles (not only chapter number)
        disp, serif, sub, fb = cg._resolve_typography_paths("Shadow Slave")
        self.assertEqual(disp, ss_font)
        self.assertEqual(serif, ss_font)
        self.assertEqual(sub, ss_font)
        self.assertTrue(fb and os.path.exists(fb))

        # Missing glyphs rendered as .notdef box (such as bullet) must fall back to DejaVu cleanly
        pil_ss = ImageFont.truetype(ss_font, 32)
        pil_fb = ImageFont.truetype(fb, 32)
        self.assertFalse(cg._font_has_glyph(pil_ss, "•"))
        self.assertTrue(cg._font_has_glyph(pil_ss, "A"))
        runs = cg._split_font_runs("Dark Fantasy • Progression", pil_ss, pil_fb)
        self.assertGreaterEqual(len(runs), 3)
        self.assertIs(runs[0][1], pil_ss)
        self.assertIs(runs[1][1], pil_fb)
        self.assertIs(runs[2][1], pil_ss)

        # Rotating IDs with delete_superseded=True deletes the old cover blobs & uploads fresh IDs
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "db.json")
            existing_db = [
                {"id": "oldposter00001111", "role": "series_poster", "original_name": "poster.webp", "path": "Shadow Slave/oldposter00001111.dat"},
                {"id": "oldcov0000002222", "role": "series_cover", "original_name": "cover.webp", "path": "Shadow Slave/oldcov0000002222.dat"},
                {"id": "oldthumb00032630", "role": "cover", "original_name": "Shadow Slave - Chapter 3263 - Fallen Tyrant_cover.webp", "path": "Shadow Slave/oldthumb00032630.dat"},
            ]
            with open(db_path, "w", encoding="utf-8") as f:
                json.dump(existing_db, f)

            committed = []
            def _fake_commit(api, repo_id, repo_type, ops, msg):
                committed.append(ops)
                return types.SimpleNamespace(oid="mockoid")

            seed = [0]
            def _fake_unique_img(path_out):
                seed[0] += 10
                Image.new("RGB", (64, 64), (seed[0], 30, 50)).save(path_out, format="WEBP")
                return True

            fake_hf = types.ModuleType("huggingface_hub")
            fake_hf.HfApi = lambda token=None: object()
            fake_hf.hf_hub_download = lambda **kw: db_path
            fake_hf.CommitOperationAdd = lambda path_in_repo, path_or_fileobj: types.SimpleNamespace(
                kind="add", path_in_repo=path_in_repo, path_or_fileobj=path_or_fileobj
            )
            fake_hf.CommitOperationDelete = lambda path_in_repo: types.SimpleNamespace(
                kind="delete", path_in_repo=path_in_repo
            )

            with patch.dict("os.environ", {"HF_TOKEN": "hf_dummy"}), \
                 patch.dict(sys.modules, {"huggingface_hub": fake_hf}), \
                 patch("hf_uploader._hf_commit_operations", side_effect=_fake_commit), \
                 patch.object(cg, "generate_series_cover", side_effect=lambda t, p: _fake_unique_img(p)), \
                 patch.object(cg, "generate_series_poster", side_effect=lambda t, p: _fake_unique_img(p)), \
                 patch.object(cg, "generate_chapter_thumbnail", side_effect=lambda **kw: _fake_unique_img(kw["output_path"])):
                res = cg.refresh_hf_series_assets_and_thumbnails(
                    "Shadow Slave",
                    token="hf_dummy",
                    out_dir=tmp,
                    delete_superseded=True,
                    rotate_ids=True,
                )

            self.assertEqual(res["refreshed_thumbnails"], 1)
            self.assertEqual(res["deleted_superseded"], 3)
            del_paths = {op.path_in_repo for op in committed[0] if getattr(op, "kind", None) == "delete"}
            add_paths = {op.path_in_repo for op in committed[0] if getattr(op, "kind", None) == "add"}
            self.assertEqual(del_paths, {
                "Shadow Slave/oldposter00001111.dat",
                "Shadow Slave/oldcov0000002222.dat",
                "Shadow Slave/oldthumb00032630.dat",
            })
            self.assertTrue(add_paths.isdisjoint(del_paths))


class TestOrvEndToEndPipelineFixes(unittest.TestCase):
    def test_synthesize_chapter_passes_explicit_output_flag_and_exact_chapter_matching(self):
        import concurrent.futures
        import zipfile

        with tempfile.TemporaryDirectory() as tmp:
            orig_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                for ch_num, ep_title in [(30, "Old Encounter"), (300, "Epilogue - Zero"), (301, "Epilogue - One")]:
                    zp = os.path.join(tmp, f"Omniscient Reader's Viewpoint - Chapter {ch_num}.zip")
                    with zipfile.ZipFile(zp, "w") as zf:
                        zf.writestr(
                            "ComicInfo.xml",
                            f"<ComicInfo><Series>Omniscient Reader's Viewpoint</Series><Title>Chapter {ch_num} - {ep_title}</Title><Number>{ch_num}</Number><Writer>Sing Shong</Writer></ComicInfo>",
                        )

                ch300_opus = os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapter 300 - Epilogue - Zero.opus")
                with open(ch300_opus, "wb") as f:
                    f.write(b"OggS" + b"X" * 2048)

                # Chapter 30 lookup must NOT match Chapter 300 substring
                with patch.object(gau, "get_audio_duration", return_value=120.0):
                    self.assertIsNone(gau._find_existing_chapter_audio(30, series_title="Omniscient Reader's Viewpoint"))
                    self.assertEqual(
                        gau._find_existing_chapter_audio(300, series_title="Omniscient Reader's Viewpoint"),
                        os.path.basename(ch300_opus),
                    )
                    self.assertIsNone(gau._find_existing_chapter_audio(300, series_title="Shadow Slave"))

                seen_cmds = []
                def fake_live(cmd, env=None):
                    seen_cmds.append((list(cmd), dict(env or {})))
                    out_idx = cmd.index("-o") + 1
                    out_file = cmd[out_idx]
                    with open(out_file, "wb") as af:
                        af.write(f"AUDIO:{out_file}".encode("utf-8"))
                    return 0

                os.environ.pop("SERIES_TITLE", None)
                with patch.object(gau, "run_command_live", side_effect=fake_live):
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        f1 = pool.submit(gau._synthesize_chapter, os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapter 300.zip"), 4, 1.0, "opus", None, None, "Omniscient Reader's Viewpoint")
                        f2 = pool.submit(gau._synthesize_chapter, os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapter 301.zip"), 4, 1.0, "opus", None, None, "Omniscient Reader's Viewpoint")
                        r1, r2 = f1.result(), f2.result()

                self.assertIn("Chapter 300", r1)
                self.assertIn("Chapter 301", r2)
                self.assertNotEqual(r1, r2)
                self.assertEqual(len(seen_cmds), 2)
                for cmd, env in seen_cmds:
                    self.assertIn("-o", cmd)
                    self.assertEqual(env.get("SERIES_TITLE"), "Omniscient Reader's Viewpoint")
                self.assertNotIn("SERIES_TITLE", os.environ)
            finally:
                os.chdir(orig_cwd)

    def test_package_chapters_bundle_rejects_duplicate_audio_collision_and_updates_actual_chapters(self):
        import hf_uploader as hfu

        with tempfile.TemporaryDirectory() as tmp:
            shared_audio = os.path.join(tmp, "duplicate.opus")
            with open(shared_audio, "wb") as f:
                f.write(b"OggS-shared")

            # Identical file path for two distinct chapter numbers must fail loudly instead of dropping chapters
            with self.assertRaises(ValueError):
                hfu.package_chapters_bundle_into_zip(
                    zip_output_path=os.path.join(tmp, "broken.zip"),
                    bundles=[
                        {"audio_path": shared_audio, "chapter_range": "300", "extra_meta": {"chapters": [300]}},
                        {"audio_path": shared_audio, "chapter_range": "301", "extra_meta": {"chapters": [301]}},
                    ],
                    series_title="Omniscient Reader's Viewpoint",
                    chapter_range="300-301",
                )

            # Distinct files with colliding basenames in separate subdirs must be disambiguated and preserved
            d1, d2 = os.path.join(tmp, "a"), os.path.join(tmp, "b")
            os.makedirs(d1)
            os.makedirs(d2)
            a1, a2 = os.path.join(d1, "output.opus"), os.path.join(d2, "output.opus")
            with open(a1, "wb") as f:
                f.write(b"audio-300")
            with open(a2, "wb") as f:
                f.write(b"audio-301")

            out_zip, entries = hfu.package_chapters_bundle_into_zip(
                zip_output_path=os.path.join(tmp, "fixed.zip"),
                bundles=[
                    {"audio_path": a1, "chapter_range": "300", "extra_meta": {"chapters": [300]}},
                    {"audio_path": a2, "chapter_range": "301", "extra_meta": {"chapters": [301]}},
                ],
                series_title="Omniscient Reader's Viewpoint",
                chapter_range="300-301",
            )
            self.assertEqual(len([e for e in entries if e["role"] == "chapter_audio"]), 2)
            self.assertEqual(sorted(e["chapter"] for e in entries if e["role"] == "chapter_audio"), [300, 301])

    def test_ensure_series_assets_uploaded_and_attaches_novel_metadata(self):
        import cover_generator as cg
        import hf_uploader as hfu
        import novel_info_manager as nim

        with tempfile.TemporaryDirectory() as tmp:
            cov_p = os.path.join(tmp, "cover.webp")
            pos_p = os.path.join(tmp, "poster.webp")
            with open(cov_p, "wb") as f:
                f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 cov")
            with open(pos_p, "wb") as f:
                f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 pos")

            committed_records = []
            fake_api = MagicMock()
            with patch.dict(os.environ, {"HF_TOKEN": "hf_test_tok"}), \
                 patch.object(hfu, "fetch_hf_db_records", return_value=[{"role": "chapter_zip"}]), \
                 patch.object(nim, "ensure_novel_assets", return_value={}), \
                 patch.object(nim, "ensure_novel_font", return_value=None), \
                 patch.object(cg, "generate_series_assets_bundle", return_value={"cover": cov_p, "poster": pos_p}), \
                 patch.object(hfu, "HfApi", return_value=fake_api), \
                 patch.object(hfu, "_hf_call_with_backoff", return_value=None), \
                 patch.object(hfu, "_update_remote_indexes", side_effect=lambda api, r, rt, t, f, recs, **kw: committed_records.extend(recs)), \
                 patch.object(nim, "get_novel_info", return_value={
                     "author": "Sing Shong",
                     "genre": "Fantasy • Apocalypse",
                     "status": "Completed",
                     "description": "Only I know the end of this world.",
                 }):
                gau._ensure_series_assets_uploaded_on_hf(["Omniscient Reader's Viewpoint"], upload_target="hf")

            roles = {r["role"] for r in committed_records}
            self.assertEqual(roles, {"series_cover", "series_poster"})
            for r in committed_records:
                self.assertEqual(r.get("author"), "Sing Shong")
                self.assertEqual(r.get("genre"), "Fantasy • Apocalypse")
                self.assertEqual(r.get("status"), "Completed")

    def test_send_zip_bundle_with_comma_thumb_and_accurate_fallback_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            zip_p = os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapters 347.zip")
            cov_p = os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapter 347 - Epilogue - Good and Evil, III_cover.webp")
            with open(zip_p, "wb") as f:
                f.write(b"PK\x03\x04" + b"Z" * 1024)
            Image.new("RGB", (64, 64), (15, 25, 45)).save(cov_p, format="WEBP")

            seen_uploads = []
            def fake_post(url, data=None, files=None, timeout=None, **kw):
                seen_uploads.append({"url": url, "data": dict(data or {}), "files": {k: v[0] for k, v in (files or {}).items()}})
                resp = MagicMock()
                resp.status_code = 200
                resp.text = '{"ok":true}'
                resp.json.return_value = {"ok": True}
                return resp

            with patch.object(tu, "get_credentials", return_value=("bot", "123")), \
                 patch.object(tu.requests, "post", side_effect=fake_post):
                ok = tu.send_zip_bundle_to_telegram(
                    zip_path=zip_p,
                    series_title="Omniscient Reader's Viewpoint",
                    chapter_range="347",
                    chapters_count=1,
                    thumb_path=cov_p,
                    hf_dl_url="https://dl.e-ux.workers.dev/?file=orv.dat",
                )
            self.assertTrue(ok)
            self.assertEqual(len(seen_uploads), 1)
            self.assertEqual(seen_uploads[0]["files"]["thumb"], "thumb.jpg")

            # Under-50MB upload failure should NOT falsely claim '>50 MB without MTProto'
            fallback_msgs = []
            with patch.object(tu, "get_credentials", return_value=("bot", "123")), \
                 patch.object(tu, "send_telegram_file", return_value=False), \
                 patch.object(tu, "send_telegram_message", side_effect=lambda txt, **kw: fallback_msgs.append(txt) or True):
                ok_fb = tu.send_zip_bundle_to_telegram(
                    zip_path=zip_p,
                    series_title="Omniscient Reader's Viewpoint",
                    chapter_range="347",
                    chapters_count=1,
                    hf_dl_url="https://dl.e-ux.workers.dev/?file=orv.dat",
                )
            self.assertTrue(ok_fb)
            self.assertTrue(fallback_msgs)
            self.assertNotIn("&gt;50 MB", fallback_msgs[0])
            self.assertIn("Bot API upload failed", fallback_msgs[0])

    def test_trigger_kaggle_cell1_embeds_tarball_fallback_and_verify_website_waf_resilient(self):
        import io
        import tarfile
        import urllib.error
        import optimize_hf_images as ohi
        import trigger_kaggle as tk

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "fonts"), exist_ok=True)
            with open(os.path.join(tmp, "generate_and_upload.py"), "w", encoding="utf-8") as f:
                f.write("# engine\n")
            with open(os.path.join(tmp, "trigger_kaggle.py"), "w", encoding="utf-8") as f:
                f.write("# trigger\n")
            with open(os.path.join(tmp, "fonts", "DejaVuSans.ttf"), "wb") as f:
                f.write(b"0" * 500_000)
            with open(os.path.join(tmp, "fonts", "Omniscient Reader's Viewpoint.otf"), "wb") as f:
                f.write(b"ORV-FONT")
            with open(os.path.join(tmp, "fonts", "Shadow Slave.otf"), "wb") as f:
                f.write(b"SS-FONT")
            b64 = tk.build_engine_code_bundle(tmp, novel_name="Omniscient Reader's Viewpoint", mode="audio_only")
            cell1_lines = tk.build_kaggle_cell1_source(
                repo_clone_url="https://x-access-token:badtok@github.com/isn-123/Audio-upload.git",
                engine_dir="/kaggle/working/engine",
                config_json="{}",
                state_json="{}",
                kaggle_api_token="kg_tok",
                kaggle_user="mlitus",
                gh_token="badtok",
                gh_repo_slug="isn-123/Audio-upload",
                api_key="fish",
                runner_id=1,
                batch_label="1/2",
                upload_target="hf",
                hf_token="hf",
                hf_repo="ausable14/DB",
                hf_folder="",
                novels_stream_api_key="ns",
                novels_stream_url="",
                tg_api_id="",
                tg_api_hash="",
                tg_bot_token="",
                tg_chat_id="",
                engine_bundle_b64=b64,
            )
            cell1_src = "".join(cell1_lines)
            self.assertIn("ENGINE_BUNDLE_B64", cell1_src)
            import base64
            with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64)), mode="r:gz") as tf:
                names = set(tf.getnames())
                self.assertIn("generate_and_upload.py", names)
                self.assertIn("fonts/Omniscient Reader's Viewpoint.otf", names)
                self.assertNotIn("trigger_kaggle.py", names)
                self.assertNotIn("fonts/DejaVuSans.ttf", names)
                self.assertNotIn("fonts/Shadow Slave.otf", names)
            ns = {}
            exec(cell1_src.split("if os.path.exists(target_dir):", 1)[0], ns)
            self.assertEqual(ns["ENGINE_BUNDLE_B64"], b64)

        # WAF 403 on /api/public/home falls back cleanly instead of throwing uncaught HTTPError
        with patch.dict(os.environ, {"NOVELS_STREAM_API_KEY": ""}, clear=False), \
             patch("urllib.request.urlopen", side_effect=urllib.error.HTTPError("https://novelstream.site/api/public/home", 403, "Forbidden", {}, None)):
            checks = ohi.verify_website_images("https://novelstream.site")
        self.assertEqual(len(checks), 1)
        self.assertTrue(checks[0].get("waf_blocked"))
        self.assertEqual(checks[0].get("status"), 403)

    def test_audiobook_pipeline_workflow_and_range_zip_preservation(self):
        import hf_uploader as hfu

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        wf_path = os.path.join(repo_root, ".github", "workflows", "audiobook_pipeline.yml")
        with open(wf_path, "r", encoding="utf-8") as f:
            wf_src = f.read()
        self.assertIn('if [ "$CHAPTER_BY_CHAPTER" = "true" ]; then', wf_src)
        self.assertIn('CMD="$CMD --chapters-per-batch 1"', wf_src)
        self.assertIn('elif [ -n "$COUNT" ]; then', wf_src)

        with tempfile.TemporaryDirectory() as tmp:
            compiled_opus = os.path.join(tmp, "Omniscient Reader's Viewpoint - Chapters 200-249.opus")
            with open(compiled_opus, "wb") as f:
                f.write(b"OggS" + b"\x00" * 128)
            zip_out = os.path.join(tmp, "out.zip")
            _, entries_meta = hfu.package_chapters_bundle_into_zip(
                zip_output_path=zip_out,
                bundles=[{"audio_path": compiled_opus, "chapter_range": "200-249", "series_title": "Omniscient Reader's Viewpoint"}],
                series_title="Omniscient Reader's Viewpoint",
                chapter_range="200-249",
            )
            self.assertEqual(entries_meta[0]["chapter"], 200)
            self.assertEqual(entries_meta[0]["start_chapter"], 200)
            self.assertEqual(entries_meta[0]["end_chapter"], 249)

            with patch.dict(os.environ, {"HF_TOKEN": "tok-test"}, clear=False), \
                 patch.object(hfu, "HfApi") as mock_api_cls, \
                 patch.object(hfu, "_hf_commit_operations", return_value=None), \
                 patch.object(hfu, "_update_remote_indexes", return_value=None):
                mock_api_cls.return_value = MagicMock()
                recs = hfu.upload_zip_bundles_to_hf(
                    bundles=[{"audio_path": compiled_opus, "chapter_range": "200-249", "series_title": "Omniscient Reader's Viewpoint"}],
                    chapters_per_zip=50,
                    path_in_repo="Omniscient Reader's Viewpoint",
                    series_title="Omniscient Reader's Viewpoint",
                    upload_telegram=False,
                )
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["original_name"], "Omniscient Reader's Viewpoint - Chapters 200-249.zip")
            self.assertEqual(recs[0]["chapter_range"], "200-249")
            self.assertEqual(recs[0]["start_chapter"], 200)
            self.assertEqual(recs[0]["end_chapter"], 249)
            self.assertEqual(recs[0]["chapters_count"], 50)

    def test_telegram_tracker_single_card_batch_and_no_getupdates_conflict(self):
        import generate_and_upload as gau

        with tempfile.TemporaryDirectory() as tmp:
            tracker = telegram_tracker.TelegramTracker()
            tracker.token = "bot-tok"
            tracker.chat_id = "12345"
            tracker._state_file = os.path.join(tmp, "tracker_r1.json")
            tracker._message_id = None

            with patch("urllib.request.urlopen") as mock_open:
                self.assertFalse(tracker.check_for_cancellation())
                mock_open.assert_not_called()

            api_calls = []

            def _fake_api(endpoint, payload):
                api_calls.append((endpoint, dict(payload)))
                return {"ok": True, "result": {"message_id": 88}}

            with patch.object(tracker, "_api_call", side_effect=_fake_api):
                tracker.start_job("ORV", "200-203 (4 chapters)", runner_id=1, reuse_existing=True)
                tracker.start_job("ORV", "Chapter 200", runner_id=1, reuse_existing=True)
                with patch.dict(os.environ, {"TG_SUPPRESS_PROGRESS": "1"}, clear=False):
                    tracker.start_job("ORV", "Subprocess should not send", runner_id=1)
                    tracker.update_progress(1, "Chunk", 40, "Child", force=True)
                tracker.complete_hf_job("ORV", "200-203", aud_size=123.4)

            self.assertEqual(api_calls[0][0], "sendMessage")
            self.assertEqual(api_calls[1][0], "editMessageText")
            self.assertEqual(api_calls[-1][0], "editMessageText")
            self.assertEqual(len(api_calls), 3)
            self.assertFalse(os.path.exists(tracker._state_file))

            ch_dir = os.path.join(tmp, "chapters")
            os.makedirs(ch_dir)
            for ch in (200, 201, 202):
                with open(os.path.join(ch_dir, f"Omniscient Reader's Viewpoint - Chapter {ch} - Test.txt"), "w", encoding="utf-8") as f:
                    f.write("Hello Dokja.")

            def fake_synth(input_file, *a, **kw):
                self.assertTrue(getattr(gau._THREAD_SERIES_CONTEXT, "suppress_progress", False))
                ap = os.path.splitext(input_file)[0] + ".opus"
                with open(ap, "wb") as f:
                    f.write(b"OggS" + os.path.basename(input_file).encode())
                return ap

            def fake_cov(**kw):
                with open(kw["output_jpg_path"], "wb") as f:
                    f.write(b"RIFF\x00\x00\x00\x00WEBPVP8 ")
                return True

            job_starts = []
            progress_updates = []
            hf_done_calls = []

            with patch.object(gau, "load_config", return_value={"chapter_by_chapter": True, "chapters_per_zip": 50, "bitrate": 64, "threads": 1, "speed": 1.0, "format": "opus", "cover_format": "webp"}), \
                 patch.object(gau, "_synthesize_chapter", side_effect=fake_synth), \
                 patch.object(gau, "generate_cover_image", side_effect=fake_cov), \
                 patch.object(gau, "get_audio_duration", return_value=42.0), \
                 patch.object(gau, "prepare_audio_metadata_and_companions", return_value={"srt": None, "lrc": None}), \
                 patch.object(gau, "notify_job_start", side_effect=lambda *a, **kw: job_starts.append((a, kw))), \
                 patch.object(gau, "notify_progress", side_effect=lambda *a, **kw: progress_updates.append((a, kw))), \
                 patch.object(gau, "notify_hf_complete", side_effect=lambda **kw: hf_done_calls.append(kw)), \
                 patch.object(gau, "_resolve_novel_author", return_value="Sing Shong"), \
                 patch.object(gau, "upload_zip_bundles_to_hf", return_value=[{"role": "chapter_zip", "chapters": [200, 201], "size_mb": 5.0}, {"role": "chapter_zip", "chapters": [202], "size_mb": 2.5}]), \
                 patch.object(gau, "_move_to_completed", return_value=None), \
                 patch.object(sys, "argv", ["generate_and_upload.py", "-i", ch_dir, "--upload-target", "hf", "--chapters-per-zip", "2", "--no-sync"]):
                gau.main()

            self.assertEqual(len(job_starts), 1)
            self.assertIn("200-202", job_starts[0][0][1])
            self.assertEqual(len(hf_done_calls), 1)
            self.assertEqual(hf_done_calls[0]["chapter_range"], "200-202")
            self.assertEqual(hf_done_calls[0]["aud_size"], 7.5)
            self.assertGreaterEqual(len(progress_updates), 4)

    def test_cf_rentry_watcher_surfaces_gh_auth_error_and_dispatches_when_valid(self):
        import subprocess

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        watcher_js = os.path.join(repo_root, "cf_rentry_watcher", "index.js")
        js_test = r"""
import assert from 'node:assert/strict';
import worker from './cf_rentry_watcher/index.js';

const dbJson = JSON.stringify([
  { role: 'chapter_audio', original_name: 'Shadow Slave - Chapter 3268 - Crossroads.opus', chapters: [3268] }
]);
const longParas = Array.from({ length: 10 }, (_, i) => `<p>Paragraph ${i + 1}: Sunny stood atop the obsidian wall with Nephis watching the horizon.</p>`).join('');
const rentryHtml = `<html><head><title>3269 Dreadful Deterrence</title></head><body><article><h1>3269 Dreadful Deterrence</h1>${longParas}</article></body></html>`;

let dispatched = false;
globalThis.fetch = async (url, opts = {}) => {
  const u = String(url);
  if (u.includes('db.json')) {
    return new Response(dbJson, { status: 200 });
  }
  if (u.includes('rentry.org/3269ss')) {
    return new Response(rentryHtml, { status: 200 });
  }
  if (u.includes('/actions/workflows/') && u.includes('/runs')) {
    const auth = opts?.headers?.Authorization || '';
    if (auth.includes('bad_tok')) {
      return new Response('Bad credentials', { status: 401 });
    }
    return new Response(JSON.stringify({ workflow_runs: [] }), { status: 200 });
  }
  if (u.includes('/dispatches')) {
    dispatched = true;
    return new Response('', { status: 204 });
  }
  throw new Error('Unexpected fetch: ' + u);
};

// 1. Expired/bad GH_PAT must surface github_auth_error in GET /status (never masked as dry_run)
const badRes = await worker.fetch(new Request('https://watcher.test/status'), { GH_PAT: 'bad_tok' });
const badBody = await badRes.json();
assert.equal(badBody.reason, 'github_auth_error');
assert.equal(badBody.ghAuth.ok, false);
assert.match(badBody.error, /HTTP 401/);

// 2. Valid GH_PAT on GET /status reports read_only_status + ghAuth.ok without dispatching
const statusRes = await worker.fetch(new Request('https://watcher.test/status'), { GH_PAT: 'good_tok' });
const statusBody = await statusRes.json();
assert.equal(statusBody.nextChapter, 3269);
assert.equal(statusBody.published, true);
assert.equal(statusBody.dispatched, false);
assert.equal(statusBody.reason, 'read_only_status');
assert.equal(statusBody.ghAuth.ok, true);
assert.equal(dispatched, false);

// 3. Scheduled cron dispatches Chapter 3269 cleanly
await worker.scheduled({}, { GH_PAT: 'good_tok' }, null);
assert.equal(dispatched, true);
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", js_test],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}")


if __name__ == "__main__":
    unittest.main()
