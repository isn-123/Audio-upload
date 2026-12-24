# 🎧 Audio-Only Novel Audiobook Generator & Auto-Uploader

An automated Python suite that extracts Web Novels and Light Novels from Google Drive (`gdrive-index-worker`), local ZIPs, or `missed_ch/`, synthesizes speech using the restored **`YouTube-upload` Fish Audio TTS generator** (`max_words=100`, `\n\n` paragraph breaks, clean `/v1/tts` payload, direct Opus concat), generates synced subtitles (`.srt`, `.lrc`, `_subtitles.json`), embeds custom-font WebP cover art and chapter markers, and publishes releases chapter-by-chapter to **Hugging Face (`ausable14/DB`)**, **Telegram**, or local `./output/`.

---

## ✨ Key Audio Architecture

- **Pure Audio Pipeline (No Video Rendering Overhead)**: Skips 12fps frame rendering and defaults Kaggle runners to **unlimited CPU** (zero weekly GPU quota burned).
- **Restored `YouTube-upload` TTS Generator (`audiobook_generator.py`)**:
  - Uses exact `YouTube-upload` chunking (`max_words=100`, `threads=16`), `\n\n` paragraph breaks, text sanitizer, and clean Fish Audio `/v1/tts` payload (`format=opus`, `opus_bitrate=64000`, `normalize=true`, `latency=balanced`, `speed=1.0`) concatenated directly via FFmpeg (`libopus 64k`).
  - Preserves original `YouTube-upload` pacing, breath pauses, and natural vocal dynamics (zero `silenceremove`, zero synthetic noise, zero `loudnorm` compression).
- **Polished Cover Typography & Telegram Release Cards**: Renders word-wrapped editorial serif cover panels (preventing title overlap/truncation), cleans filenames (`:` → ` - `), removes stale `(Manual)` badges/button remnants, and uses compact HTML release cards with inline URL buttons and tagged `sendAudio` metadata.

---

## 🚀 Usage

### Single-Chapter or Batch Synthesis
```bash
# Extract next scheduled chapters from GDrive / local ZIP
python3 extract_novel_chapters.py

# Synthesize, master, tag, and upload in bundled 50-chapter ZIP_STORED archives to Hugging Face (default)
python3 generate_and_upload.py -i ./chapters/ --upload-target hf --chapters-per-zip 50

# Repackage existing loose HF chapter blobs into 50-chapter ZIPs & send to Telegram
python3 hf_uploader.py --repackage-zips "Lord of the Mysteries" --chapters-per-zip 50 --upload-telegram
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

- `audiobook_generator.py` — Restored `YouTube-upload` Fish Audio TTS generator (`max_words=100`, `threads=16`, `format=opus`, `bitrate=64`, `latency=balanced`, `\n\n` paragraph breaks, direct FFmpeg concat) with `resolve_chapter_metadata()` env/filename fallbacks (`SERIES_TITLE`, `Chapter [- ] N`) when `ComicInfo.xml` is absent, `cover_generator.py` WebP thumbnails, and `audio_utils.py` metadata/chapter tagging
- `cover_generator.py` — Novel-specific `.otf`/`.ttf` custom font renderer generating `1280x720` chapter thumbnails, `800x1200` (2:3) series covers, and `1920x1080` (16:9) series hero posters in WebP/JPEG (applying the novel's exclusive font across headers/titles/subtitles with `.notdef`-aware DejaVu symbol fallback, optional `--chapters`, `--rotate-ids`, and `--delete-superseded` during `--refresh-thumbnails`)
- `audio_mastering.py` — Chunk validation, non-destructive WAV assembly (`trim_silence=False`, `chunk_crossfade_ms=0.0`, `apply_loudnorm=False` by default to match `YouTube-upload` dynamics & pauses), `0.38s` `paragraph_pause_sec` for multi-chunk boundaries, optional inter-chunk RMS safety balancing, Whisper alignment
- `audio_utils.py` — Duration probing, lossless audio stitching, SRT/LRC generation, chapter & WebP/JPEG cover embedding
- `ambient_mixer.py` — Optional EQ-shaped rain/thunder ambient mixer (`normalize=0`)
- `generate_and_upload.py` — Chapter-by-chapter batch orchestrator (`chapter_by_chapter: true`, `chapters_per_batch=1` default, concurrent multi-chapter synthesis with per-chapter `-o` output path isolation, thread-local `SERIES_TITLE` context, exact word-boundary chapter audio reuse, `--series-title`, `--chapters-per-zip` / `--no-zip` / `--upload-telegram` uncompressed ZIP bundling, automatic `series_cover` / `series_poster` HF upload check before sync, automatic NovelsStream HF post-upload sync unless `--no-sync`) & release dispatcher (`hf`, `telegram`, `none`)
- `rentry_shadow_slave.py` — Exclusive Shadow Slave Rentry poller & pipeline runner (`rentry.org`/`rentry.co` HTML parser, placeholder detection, `"Chapter - <N> - <Title>"` header formatting, GDrive metadata sync from `?id=1B-XvwaUiEi6d4F1q3fkt9UmbMhy2iZLu`, HF dedup, synthesis & NovelsStream sync with `new_chapter_detect`)
- `cf_rentry_watcher/` — Standalone decoupled Cloudflare Worker (`shadow-slave-rentry-watcher`, `*/5 * * * *` cron, dedicated D1 `WATCHER_DB` `shadow-slave-watcher-db`) that checks HF `Shadow Slave/db.json` + Rentry `<next>ss`, exposes read-only `/status` diagnostics (`ghAuth`, `lastRun`, `publishing`, `discord`), dispatches `shadow_slave_rentry.yml` on new chapters, publishes complete chapter `.txt` attachments (`<N> - <Title>.txt`) + Telegraph reader links to Telegram, and hosts an independent official Discord Bot REST forwarder for 3 preconfigured channels
- `stitch_and_upload.py` — Multi-runner audio part stitcher (with automatic NovelsStream HF post-upload sync unless `--no-sync`)
- `extract_novel_chapters.py`, `novel_info_manager.py`, `matrix_scheduler.py` — GDrive (hierarchical `Audio/|Chapters/|Metadata/` + flat folders, with exponential-backoff retries on transient TLS/network timeouts) and local ZIP chapter/font/asset ingestion & `state.json` scheduler
- `reconstruct_audiobooks.py` — Resumable existing-audiobook reconstructor with default `--split-chapters` chapter-by-chapter extraction (automatically skips chapters already covered by long-form multi-chapter releases unless `--force`, `--from-audit` to reuse saved `chapter_timeline` & `excluded_spans` without re-running Whisper, `--require-cached-audit` to enforce zero Whisper calls on uncached parts, `--missing-chapters {skip,generate}` to skip absent chapters cleanly or synthesize them with Fish Audio TTS into the same batched ZIPs, `--chapters` / `--max-chapters` daily batch controls, `--chapters-per-zip` / `--upload-telegram` multi-chapter `ZIP_STORED` bundling across parts whenever 2+ chapters are produced while uploading solo 1-chapter runs directly, cross-part/cross-slice boundary chapter stitching, `--stitch-hf-pair` explicit HF fragment repair, Whisper `temperature=0.0, language="en"` speedup, boundary-snapped to Whisper chapter pauses), silence/corruption detector, and alignment auditor
- `audits/lotm_precomputed.json` — Verified cached timestamp timelines & skip/intro exclusions for `Lord of the Mysteries` Parts 1–33 (Chapters 1–615, 634–847, 850–915, 935–1250, 1252–1401; with Part 29 `+1` chapter-number offset corrected against GDrive chapter titles and Parts 25/32 boundary overlaps resolved) for zero-Whisper splitting
- `optimize_hf_images.py` — Idempotent one-time Hugging Face image WebP optimizer preserving references & verifying replacements
- `trigger_novels_stream_sync.py` — NovelsStream `/api/ext/sync` trigger & job-status poller (`--per-novel`, `--split-operations`, `--stall-timeout`, `--sync-fallback` with transient `409 Conflict` lock retries, shared `run_post_upload_sync` helper, uses `NOVELS_STREAM_API_KEY` env secret)
- `hf_uploader.py`, `telegram_uploader.py`, `telegram_tracker.py`, `telegram_bot.py` — Delivery & monitoring integrations (`hf_uploader.py` builds uncompressed `ZIP_STORED` bundles with collision guards, exact local-header byte offsets, multi-chapter range preservation, `novel_info_manager` metadata on `series_cover`/`series_poster`, `chapter_zip` `db.json`/`manifest.json` index records, `--repackage-zips NOVEL`, `--prune-single-duplicates NOVEL` with `--uploaded-on YYYY-MM-DD` / `--dry-run`, and `--purge-chapters NOVEL` with optional `--chapters` filter & `--dry-run`; `telegram_uploader.py` uses `requests.post` multipart uploads immune to commas/apostrophes in chapter or thumbnail filenames, converts `.webp` cover cards cleanly for Telegram `sendPhoto`, and adds `send_zip_bundle_to_telegram`; `telegram_tracker.py` uses thread-safe atomic `/tmp` state writes, single run-level progress cards across multi-chapter individual runs, `TG_SUPPRESS_PROGRESS` child subprocess isolation, and opts out of `getUpdates` polling unless `TG_POLL_CANCEL=1` to avoid `409 Conflict` with `telegram_bot.py`; `telegram_bot.py` surfaces full subprocess dispatch errors)
- `trigger_kaggle.py`, `kaggle_notebook/audio-mega-pipeline.ipynb` — Kaggle CPU/GPU runner launcher (embeds a compact <450 KB multi-line `.tar.gz` engine + active-novel font bundle fallback in Cell 1 when private `git clone` fails / `GH_PAT` expires, forwards `--chapters-per-zip`, and forwards `NOVELS_STREAM_API_KEY` & `trigger_sync` so Kaggle HF uploads auto-sync to NovelsStream)
- `.github/workflows/` — `run_on_kaggle.yml` (uses fresh `${{ secrets.GITHUB_TOKEN }}` in `advance-state-pointers` gated on runner success and committing before `git pull --rebase`), `audiobook_pipeline.yml` (enforces `chapter_by_chapter: true` from `config.json` by passing `--chapters-per-batch 1` with `--chapters-per-zip` so `count` never merges individual chapters into single compilation `.opus` files unintentionally), `process_missed_chapters.yml` (each passing `NOVELS_STREAM_API_KEY` + optional `trigger_sync` toggle), `optimize_hf_images.yml` (dynamic novel discovery in `--novels` & sync, WAF-resilient `verify_website_images`, supports `novels`, `chapters`, `rotate_ids`, `delete_superseded`, and `skip_image_optimization` filters for surgical HF thumbnail replacement), `lotm_daily_batch.yml` (automated daily 100-chapter zero-Whisper LOTM 50-ch ZIP upload + Telegram delivery & `new_chapter_detect`/`audiobook_metadata`/`audiobook_resources`/`covers`/`novel_metadata` sync, with `repackage_existing_zips`, `chapters_per_zip`, `upload_telegram`, `sync_only`), `shadow_slave_rentry.yml` (on-demand Shadow Slave Rentry chapter extractor & audiobook publisher triggered by `cf_rentry_watcher`), `reconstruct_and_sync.yml` (`chapters`, `max_chapters`, `chapters_per_zip`, `upload_telegram`, `require_cached_audit`, `use_kaggle_gpu`, `wait_for_kaggle`, `attach_kaggle`, `parts=sync-only`, `stitch_hf_pairs`, `purge_hf_chapters`, `purge_chapters_filter`, `prune_single_duplicates`, `prune_uploaded_date`), `ci.yml`
