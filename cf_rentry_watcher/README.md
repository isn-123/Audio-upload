# Shadow Slave Rentry Standalone Watcher Worker

Lightweight standalone Cloudflare Worker (`shadow-slave-rentry-watcher`) completely decoupled from `novels-stream`.

## How It Works
- Runs on a free Cloudflare Cron Trigger (`*/5 * * * *`).
- Checks `https://huggingface.co/datasets/ausable14/DB/resolve/main/Shadow%20Slave/db.json` for the highest uploaded Shadow Slave chapter (`maxHfChapter`, starting from `FLOOR_CHAPTER = 3263`).
- Fetches `https://rentry.org/<next>ss` (falling back to `https://rentry.co/<next>ss`).
- Exits cleanly in milliseconds if the page does not exist or is an empty pre-created placeholder (e.g. `<h1>3263</h1>` with no story paragraphs).
- When a real published chapter is detected, checks GitHub Actions runs on `shadow_slave_rentry.yml` so no duplicate run is queued, and dispatches `workflow_dispatch` using the `GH_PAT` Worker secret.

## Endpoints
- `GET /` or `GET /status` — Read-only JSON diagnostic status (verifies `GH_PAT` auth, checks active GitHub workflow runs, and includes cached `lastRun` cron diagnostics without dispatching workflows or exposing secrets).
- `POST /check` — Authenticated manual probe/dispatch endpoint (`Authorization: Bearer <token>`; pass `?dry=1` for dry-run).

## Worker Bindings / Secrets
- Plain vars (`wrangler.jsonc`): `HF_REPO`, `GH_REPO`, `GH_WORKFLOW_FILE`, `RENTRY_SUFFIX`, `FLOOR_CHAPTER`
- Required secret (`secret_text`): `GH_PAT` (with `repo` and `workflow` scope)
