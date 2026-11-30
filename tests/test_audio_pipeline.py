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
        raw = "Sunny spent $1,250.50 & gained +50 Strength, 10× boost, Rank S+, HP: 100/100 on 2026/11/30!"
        cleaned = ag.clean_text(raw)
        self.assertIn("1250 dollars and 50 cents", cleaned)
        self.assertIn("and gained plus 50 Strength", cleaned)
        self.assertIn("10 times boost", cleaned)
        self.assertIn("Rank S plus", cleaned)
        self.assertIn("100 out of 100", cleaned)
        self.assertIn("2026 11 30", cleaned)
        self.assertNotIn("2026 out of 11", cleaned)

    def test_roman_numerals_preserve_pronoun_i(self):
        raw = "Volume IV: I entered Tier IX while I waited in Part II."
        cleaned = ag.clean_text(raw)
        self.assertIn("Volume 4", cleaned)
        self.assertIn("Tier 9", cleaned)
        self.assertIn("Part 2", cleaned)
        self.assertIn("I entered", cleaned)
        self.assertIn("while I waited", cleaned)

    def test_system_brackets_and_raw_stage_directions(self):
        raw = "(whispering) [True Name: Lost from Light]."
        cleaned = ag.clean_text(raw, preserve_s2_tags=False)
        self.assertNotIn("whispering", cleaned)
        self.assertIn("True Name: Lost from Light.", cleaned)
        self.assertNotIn(", .", cleaned)

    def test_expressions_injected_after_clean_survive_chunking(self):
        paragraphs = [
            "Chapter 12: Silent Blade",
            'Sunny whispered softly, "Stay back behind the shadow."',
            "***",
            'Kai laughed loudly and shouted, "Look at that beast!"',
        ]
        records = ag.build_chunks_with_metadata(
            paragraphs=paragraphs,
            paragraphs_display=paragraphs,
            max_words=120,
            expressions=True,
            expression_intensity="balanced",
        )
        self.assertGreaterEqual(len(records), 3)
        self.assertTrue(records[0]["is_title"])
        self.assertEqual(records[0]["spoken"], "Chapter 12: Silent Blade")
        self.assertIn("[whispering]", records[1]["spoken"])
        self.assertTrue(records[1]["scene_break_after"])
        self.assertIn("[laughing]", records[2]["spoken"])
        # Original display text must preserve raw novel text without TTS tags
        self.assertNotIn("[whispering]", records[1]["display"])
        self.assertEqual(records[1]["sentences_display"], ['Sunny whispered softly, "Stay back behind the shadow."'])

    def test_stutter_and_ellipsis_sentence_splitting(self):
        text = 'He froze. "W-What is that?!" she cried... Then silence fell.'
        sents = ag.split_into_sentences(text)
        self.assertEqual(len(sents), 3)
        self.assertEqual(sents[1], '"W-What is that?!" she cried...')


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

    def test_call_tts_api_fallback_and_validation(self):
        valid_wav = _make_sine_wav_bytes(0.6)
        resp_422 = MagicMock(status_code=422, text='{"detail":"unexpected field prosody"}')
        resp_422.json.return_value = {"detail": "unexpected field prosody"}
        resp_200 = MagicMock(status_code=200, content=valid_wav)

        with patch("audiobook_generator.requests.post", side_effect=[resp_422, resp_200]) as mock_post:
            out = ag.call_tts_api("test-key", "Hello Sunny", "voice-1", format="wav")
            self.assertEqual(out, valid_wav)
            self.assertEqual(mock_post.call_count, 2)
            second_payload = mock_post.call_args_list[1].kwargs["json"]
            self.assertNotIn("prosody", second_payload)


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
        forbidden = ["ghp_", "hf_" + "atYf", "KGAT_", "GOCSPX-"]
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


if __name__ == "__main__":
    unittest.main()
