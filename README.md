# 🎧 Audio-Only Novel Audiobook Generator & Auto-Uploader

An automated Python suite that extracts Web Novels and Light Novels from Google Drive (`gdrive-index-worker`), local ZIPs, or `missed_ch/`, synthesizes speech with **Fish Audio S2.1**, applies studio voice mastering (lossless WAV synthesis, EBU R128 `-16 LUFS` normalization, structural pauses, and single-pass Opus/MP3 encoding), generates sentence-level synced subtitles (`.srt`, `.lrc`, `_subtitles.json`), embeds cover art and chapter markers, and publishes releases to **Hugging Face (`ausable14/DB`)**, **Telegram**, or local `./output/`.

---

## ✨ Key Audio Improvements Over `YouTube-upload`

- **Pure Audio Pipeline (No Video Rendering Overhead)**: Skips 12fps frame rendering and defaults Kaggle runners to **unlimited CPU** (zero weekly GPU quota burned).
- **Lossless Intermediate WAV + Single-Pass Encoding**: Synthesizes chunks in lossless PCM WAV, eliminating double-lossy compression artifacts and Ogg boundary clicks.
- **Continuous Studio Narration (`audio_mastering.py` & `audiobook_generator.py`)**:
  - Groups consecutive narrative paragraphs into larger coherent blocks (`max_words=420`, `min_words=85`) with Fish Audio S2.1 long-form continuity (`latency=normal`, `chunk_length=300`, `condition_on_previous_chunks=true`).
  - Preserves natural vocal breath tails (`-60dB` floor trim), equalizes inter-chunk RMS loudness before assembly, and uses smooth equal-power cosine crossfades & ultra-quiet `-64 dBFS` room-tone transitions (`0.14s` breath pause, `0.65s` after chapter titles, `0.90s` at scene breaks `***`/`---`).
  - Applies high-pass rumble filtering (`75 Hz`), gentle vocal compression, and **two-pass EBU R128 loudness normalization** (`-16 LUFS`, `-1.5 dBTP`).
- **Fixed & Upgraded Fish Audio S2.1 Expressions**:
  - Sanitizes text *before* injecting Fish Audio S2.1 inline `[emotion]` cues (`[whispering]`, `[chuckle]`, `[laughing]`, `[shouting]`, `[sad]`, `[sigh]`, `[angry]`, `[gasping]`, `[excited]`) so tags survive into the TTS payload.
  - Passes S2.1 sampling & prosody tuning (`temperature`, `top_p`, `chunk_length`, `prosody`) with automatic schema fallback and audio byte/duration validation on every chunk.
- **Narration-First Text Normalization**: Expands currency (`$500` -> `500 dollars`), `&`, multipliers (`10×`), `#1`, stuttered dialogue (`W-What` -> `W... What`), Roman numerals in headings/ranks, and deduplicates repeated chapter titles.
- **Sentence-Level Synced Subtitles & Correct Tag Order**: Builds sentence-level `_subtitles.json`, `.srt`, and `.lrc` anchored to exact measured WAV chunk timings (plus optional `--align whisper`), embeds chapter markers FIRST, and cover art + LRC + transcript LAST.
- **Fixed `ambient_mixer.py`**: Uses `normalize=0` on FFmpeg `amix` if ambient rain is explicitly enabled (defaults to `"none"` in `config.json`).
- **Polished Cover Typography & Telegram Release Cards**: Renders word-wrapped editorial serif cover panels (preventing title overlap/truncation), cleans filenames (`:` → ` - `), removes stale `(Manual)` badges/button remnants, and uses compact HTML release cards with inline URL buttons and tagged `sendAudio` metadata.

---

## 🚀 Usage

### Single-Chapter or Batch Synthesis
```bash
# Extract next scheduled chapters from GDrive / local ZIP
python3 extract_novel_chapters.py

# Synthesize, master, tag, and upload to Hugging Face (default)
python3 generate_and_upload.py -i ./chapters/ --upload-target hf
```

### Direct Generator CLI
```bash
python3 audiobook_generator.py \
  -i "chapter.zip" \
  -f opus \
  -b 64 \
  -t 16
```

### Multi-Runner Audio Stitcher
```bash
python3 stitch_and_upload.py --hf-fetch --novel "Reverend Insanity" --chapters "81-120" --upload-target hf
```

---

## 🔐 Required GitHub Actions Secrets

Configure these in **Settings → Secrets and variables → Actions** before running workflows:
- `FISH_AUDIO_API_KEY` — Fish Audio TTS API key
- `HF_TOKEN` — Hugging Face write token (`ausable14/DB`)
- `KAGGLE_API_TOKEN` — Kaggle API token (for `run_on_kaggle.yml`)
- `GH_PAT` — GitHub PAT with `repo` scope (so Kaggle runners can clone this private repo)
- `NOVELS_STREAM_API_KEY` — NovelsStream external sync API Bearer token (`/api/ext/sync`)
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` — Optional Telegram progress & release notifications
- `TG_API_ID`, `TG_API_HASH` — Optional Pyrogram MTProto credentials for >50 MB Telegram uploads

---

## 📁 Project Layout

- `audiobook_generator.py` — Text extraction, narration cleaning, whole-chapter continuous Fish Audio S2.1 synthesis (`max_words=3000`, `chunk_length=300`, `condition_on_previous_chunks=true`, `latency=balanced`, `temperature=0.75`, `top_p=0.75`, streaming download, space-joined narrative flow with guaranteed paragraph-end punctuation), cover art, and subtitle generation
- `cover_generator.py` — Novel-specific `.otf`/`.ttf` custom font renderer generating `1280x720` chapter thumbnails, `800x1200` (2:3) series covers, and `1920x1080` (16:9) series hero posters in WebP/JPEG
- `audio_mastering.py` — Chunk validation, leading-only `-72dB` dead-air conditioning (`trim_trailing=False` to preserve trailing breath tails), `0.38s` `paragraph_pause_sec` for multi-chunk boundaries, inter-chunk RMS balancing (`max_shift=4.5dB`, deadband `1.2dB`), smooth cosine crossfades with zero static noise, transparent 2-pass `-18 LUFS` linear normalization, Whisper alignment
- `audio_utils.py` — Duration probing, lossless audio stitching, SRT/LRC generation, chapter & WebP/JPEG cover embedding
- `ambient_mixer.py` — Optional EQ-shaped rain/thunder ambient mixer (`normalize=0`)
- `generate_and_upload.py` — Chapter-by-chapter batch orchestrator (`chapter_by_chapter: true`, `chapters_per_batch=1` default, concurrent multi-chapter synthesis with locked index updates) & release dispatcher (`hf`, `telegram`, `none`)
- `stitch_and_upload.py` — Multi-runner audio part stitcher
- `extract_novel_chapters.py`, `novel_info_manager.py`, `matrix_scheduler.py` — GDrive (hierarchical `Audio/|Chapters/|Metadata/` + flat folders, with exponential-backoff retries on transient TLS/network timeouts) and local ZIP chapter/font/asset ingestion & `state.json` scheduler
- `reconstruct_audiobooks.py` — Resumable existing-audiobook reconstructor with default `--split-chapters` chapter-by-chapter extraction (`--from-audit` to reuse saved `chapter_timeline` & `excluded_spans` without re-running Whisper, Whisper `temperature=0.0, language="en"` speedup, boundary-snapped to Whisper chapter pauses, batched HF commits via `upload_bundles_batch_to_hf`), silence/corruption detector, and alignment auditor
- `optimize_hf_images.py` — Idempotent one-time Hugging Face image WebP optimizer preserving references & verifying replacements
- `trigger_novels_stream_sync.py` — NovelsStream `/api/ext/sync` trigger & job-status poller (uses `NOVELS_STREAM_API_KEY` env secret)
- `hf_uploader.py`, `telegram_uploader.py`, `telegram_tracker.py`, `telegram_bot.py` — Delivery & monitoring integrations
- `trigger_kaggle.py`, `kaggle_notebook/audio-mega-pipeline.ipynb` — Kaggle CPU/GPU runner launcher
- `.github/workflows/` — `run_on_kaggle.yml`, `audiobook_pipeline.yml`, `process_missed_chapters.yml`, `optimize_hf_images.yml`, `reconstruct_and_sync.yml` (`use_kaggle_gpu`, `wait_for_kaggle` fire-and-forget toggle, `attach_kaggle`), `ci.yml`
