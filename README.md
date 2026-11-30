# 🎧 Audio-Only Novel Audiobook Generator & Auto-Uploader

An automated Python suite that extracts Web Novels and Light Novels from Google Drive (`gdrive-index-worker`), local ZIPs, or `missed_ch/`, synthesizes speech with **Fish Audio S2.1**, applies studio voice mastering (lossless WAV synthesis, EBU R128 `-16 LUFS` normalization, structural pauses, and single-pass Opus/MP3 encoding), generates sentence-level synced subtitles (`.srt`, `.lrc`, `_subtitles.json`), embeds cover art and chapter markers, and publishes releases to **Hugging Face (`ausable14/DB`)**, **Telegram**, or local `./output/`.

---

## ✨ Key Audio Improvements Over `YouTube-upload`

- **Pure Audio Pipeline (No Video Rendering Overhead)**: Skips 12fps frame rendering and defaults Kaggle runners to **unlimited CPU** (zero weekly GPU quota burned).
- **Lossless Intermediate WAV + Single-Pass Encoding**: Synthesizes chunks in lossless PCM WAV, eliminating double-lossy compression artifacts and Ogg boundary clicks.
- **Studio Mastering (`audio_mastering.py`)**:
  - Trims only leading/trailing dead air while preserving internal speech pacing.
  - Adds 8ms anti-click edge fades and deterministic silence gaps (`0.65s` after chapter headers, `0.35s` between chunks, `0.95s` at scene breaks `***`/`---`).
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
- `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` — Optional Telegram progress & release notifications
- `TG_API_ID`, `TG_API_HASH` — Optional Pyrogram MTProto credentials for >50 MB Telegram uploads

---

## 📁 Project Layout

- `audiobook_generator.py` — Text extraction, narration cleaning, Fish Audio S2.1 synthesis, cover art, and subtitle generation
- `audio_mastering.py` — Chunk validation, silence trimming, structural pauses, 2-pass `-16 LUFS` mastering, Whisper alignment
- `audio_utils.py` — Duration probing, lossless audio stitching, SRT/LRC generation, chapter & cover embedding
- `ambient_mixer.py` — Optional EQ-shaped rain/thunder ambient mixer (`normalize=0`)
- `generate_and_upload.py` — Batch orchestrator & release dispatcher (`hf`, `telegram`, `none`)
- `stitch_and_upload.py` — Multi-runner audio part stitcher
- `extract_novel_chapters.py`, `novel_info_manager.py`, `matrix_scheduler.py` — GDrive/local ZIP chapter ingestion & `state.json` scheduler
- `hf_uploader.py`, `telegram_uploader.py`, `telegram_tracker.py`, `telegram_bot.py` — Delivery & monitoring integrations
- `trigger_kaggle.py`, `kaggle_notebook/audio-mega-pipeline.ipynb` — Kaggle CPU/GPU runner launcher
- `.github/workflows/` — `run_on_kaggle.yml`, `audiobook_pipeline.yml`, `process_missed_chapters.yml`
