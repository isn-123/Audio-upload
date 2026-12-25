# Shadow Slave Rentry Standalone Watcher Worker

Lightweight standalone Cloudflare Worker (`shadow-slave-rentry-watcher`) completely decoupled from `novels-stream`.

## Architecture & Features
1. **Rentry Audio Pipeline Watcher (Preserved Core)**
   - Runs on a free Cloudflare Cron Trigger (`*/5 * * * *`).
   - Checks `https://huggingface.co/datasets/ausable14/DB/resolve/main/Shadow%20Slave/db.json` for the highest uploaded Shadow Slave chapter (`hfMaxChapter`, starting from `FLOOR_CHAPTER = 3263`).
   - Fetches `https://rentry.org/<next>ss` (falling back to `https://rentry.co/<next>ss`), ignoring empty pre-created placeholders.
   - Checks GitHub Actions runs on `shadow_slave_rentry.yml` so no duplicate run is queued, and dispatches `workflow_dispatch` using `GH_PAT`.
2. **Automatic Telegram TXT Uploads (`publisher.js`)**
   - Extracts full story prose preserving `\n\n` paragraph breaks and stripping nav links/permalinks/warning boxes.
   - Generates `<Chapter> - <Title>.txt` (UTF-8) and uploads via Telegram `sendDocument` with retry/backoff and D1 duplicate prevention.
3. **Automatic Telegraph Publishing (`publisher.js`)**
   - Uses the official Telegraph API (`POST /createPage`) with `title: "<Chapter> <Title>"` and paragraph DOM nodes (60 KB safety guard).
   - Note: Telegraph's official API does not support arbitrary custom `path` values and appends `-MM-DD` to generated slugs (e.g. `https://telegra.ph/3281-Marching-Legions-12-24`). Returned URLs are saved in D1 so chapters are never duplicated.
   - Delivers both the Telegraph link and the `.txt` attachment in one Telegram channel post (`editMessageCaption` syncs the link if Telegraph succeeds on a later retry).
4. **Independent Discord-to-Telegram Forwarder (`discord_forwarder.js`)**
   - Uses the official Discord Bot REST API v10 (`Authorization: Bot <token>` — no user tokens or self-bots).
   - Live configuration mirrors all three followed Guilty Guild Announcement channels (`982237628168540210` `#announcements`, `982238059359797278` `#chapter_updates`, and `1541500699492487238` `#wc_chapter_updates` from guild `982182985862377522`) into server `1552625222195224576`, channel `1552625223684067330` (`#general`), read via bot `Free_Slave` (`1585964209659715624`). *(The code defaults in `discord_forwarder.js` still retain the original three source channel IDs.)*
   - Individual channels can be enabled/disabled via the `DISCORD_CHANNELS` JSON var.
   - Snapshots the latest message ID on first poll so historical messages are never forwarded.
   - Preserves text, links, basic markdown formatting, channel name, author display name, embeds, image attachments (`sendPhoto` <= 10 MB), and documents (`sendDocument` <= 20 MB Worker memory safety cap, with link fallback if larger or unavailable).
   - Runs in an isolated `try/catch` inside `scheduled()` so Discord errors never affect chapter watching or publishing.
5. **Persistent State (`db.js`)**
   - Uses a dedicated Cloudflare D1 database (`shadow-slave-watcher-db`, binding `WATCHER_DB`) for strongly consistent deduplication and retry queues (`published_chapters`, `discord_channels`, `discord_messages`, `watcher_meta`).

## Endpoints
- `GET /` or `GET /status` — Read-only JSON diagnostic status (checks `GH_PAT` auth, reports `lastRun`, `publishing`, and `discord` stats without dispatching workflows or exposing secrets).
- `POST /check` — Authenticated manual Rentry watcher probe/dispatch (`Authorization: Bearer <token>`; pass `?dry=1` for dry-run).
- `POST /admin/telegraph/init` — Authenticated one-time official Telegraph `createAccount` helper (no-op once `TELEGRAPH_ACCESS_TOKEN` is set unless `?force=1`).
- `POST /admin/publish-chapter?chapter=<N>` — Authenticated manual TXT + Telegraph publisher (`&dry=1`, `&force=1`).
- `POST /admin/discord-check` — Authenticated manual Discord forwarder cycle (`?dry=1`).

## Required Bindings & Secrets
- **D1 Binding:** `WATCHER_DB` → `shadow-slave-watcher-db` (`9d9fba55-aa8c-44e3-9cb2-ae52d2d218d9`)
- **Plain vars (`wrangler.jsonc`):** `HF_REPO`, `GH_REPO`, `GH_WORKFLOW_FILE`, `RENTRY_SUFFIX`, `FLOOR_CHAPTER`, `TELEGRAM_CHAT_ID`, `TELEGRAM_CHANNEL_USERNAME`, `TELEGRAPH_API_BASE`, `TELEGRAPH_AUTHOR_NAME`, `MAX_PUBLISH_PER_CYCLE`, `DISCORD_ENABLED`, `DISCORD_GUILD_ID`, `DISCORD_CHANNELS`
- **Secrets (`secret_text`, never committed):**
  - `GH_PAT` (`repo` + `workflow` scope)
  - `TELEGRAM_BOT_TOKEN` (bot must be admin of `TELEGRAM_CHAT_ID` with post/edit permissions)
  - `TELEGRAPH_ACCESS_TOKEN` (official Telegraph account token)
  - `DISCORD_BOT_TOKEN` *(optional — required only once an official Discord bot is invited to the server with `View Channel` and `Read Message History` on the monitored channels)*
  - `WATCHER_ADMIN_TOKEN` *(optional — falls back to `GH_PAT` for `/check` and `/admin/*`)*

## Discord Note (Non-Owner Servers)
Official Discord bots can only be invited to a server by someone with `Manage Server` permission. Because self-bots/user tokens violate Discord ToS, leave `DISCORD_BOT_TOKEN` unset until either:
- A server admin invites your official bot with `View Channel` + `Read Message History`, **or**
- The channels are Discord Announcement channels that you **Follow** into your own server, where you can add your bot and swap `DISCORD_CHANNELS` to your server's mirrored channel IDs.
