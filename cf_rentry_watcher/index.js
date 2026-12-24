/**
 * Standalone Cloudflare Worker: Shadow Slave Rentry Chapter Watcher
 *
 * Runs on a free 5-minute Cron Trigger (and read-only status endpoint GET /status)
 * completely decoupled from `novels-stream`.
 *
 * Preserves existing behavior:
 * 1. Polls HF `Shadow Slave/db.json` for latest uploaded chapter.
 * 2. Probes `<next>ss` on Rentry (`rentry.org` with `rentry.co` fallback).
 * 3. Dispatches `shadow_slave_rentry.yml` via GitHub Actions `workflow_dispatch`.
 *
 * Additive features (each isolated in its own try/catch with D1 persistence):
 * 4. Uploads complete chapter `.txt` files to Telegram (`<N> - <Title>.txt`).
 * 5. Publishes complete chapters on Telegraph (official API) and pairs the link with Telegram.
 * 6. Forwards new messages + attachments from 3 configured Discord channels via official Bot REST API.
 */

import { getPublishingStats, getWatcherMeta, setWatcherMeta } from './db.js';
import { getDiscordStatusSummary, runDiscordForwarderCycle } from './discord_forwarder.js';
import {
  buildChapterTxtContent,
  createTelegraphAccount,
  processPendingChapterRetries,
  publishChapterToTelegramAndTelegraph
} from './publisher.js';

const DEFAULT_HEADERS = {
  'User-Agent': 'ShadowSlaveRentryWatcher/1.0 (+https://github.com/isn-123/Audio-upload)',
  Accept: 'text/html,application/xhtml+xml,application/json,*/*;q=0.8'
};

function decodeHtmlEntities(input) {
  return String(input || '')
    .replace(/&nbsp;/gi, ' ')
    .replace(/&amp;/gi, '&')
    .replace(/&lt;/gi, '<')
    .replace(/&gt;/gi, '>')
    .replace(/&quot;/gi, '"')
    .replace(/&#39;|&apos;/gi, "'")
    .replace(/&mdash;/gi, '—')
    .replace(/&ndash;/gi, '–')
    .replace(/&hellip;/gi, '…')
    .replace(/&#(\d+);/g, (_, dec) => {
      const code = Number(dec);
      return Number.isFinite(code) ? String.fromCodePoint(code) : _;
    })
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
      const code = parseInt(hex, 16);
      return Number.isFinite(code) ? String.fromCodePoint(code) : _;
    });
}

function stripTags(html) {
  return decodeHtmlEntities(String(html || '').replace(/<br\s*\/?>/gi, ' ').replace(/<[^>]*>/g, ' '))
    .replace(/¶/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function cleanChapterHeading(headingText, expectedChapter = null) {
  const clean = String(headingText || '')
    .replace(/¶/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!clean) return { chapter: expectedChapter, title: '' };
  const m = /^(?:Shadow\s+Slave\s*[-–—:]\s*)?(?:Chapter\s*[-–—:]?\s*)?(\d+)\s*(?:[-–—:]\s*(.*)|(.+))?$/i.exec(clean);
  if (m) {
    const ch = Number(m[1]);
    const rawTitle = m[2] !== undefined ? m[2] : (m[3] || '');
    return {
      chapter: Number.isFinite(ch) ? ch : expectedChapter,
      title: rawTitle.replace(/^[-–—:\s]+|[-–—:\s]+$/g, '').trim()
    };
  }
  return { chapter: expectedChapter, title: clean };
}

export function parseRentryArticleHtml(htmlText, expectedChapter = null) {
  const rawHtml = String(htmlText || '');
  const titleMatch = /<title[^>]*>([\s\S]*?)<\/title>/i.exec(rawHtml);
  const pageTitle = titleMatch ? stripTags(titleMatch[1]) : '';
  if (!rawHtml || /^(?:what|404|not found|error 404)$/i.test(pageTitle)) {
    return {
      chapter: expectedChapter,
      title: '',
      published: false,
      paragraphs: [],
      formattedText: '',
      paragraphCount: 0,
      wordCount: 0,
      nextSlug: null
    };
  }

  const artMatch = /<article\b[^>]*>([\s\S]*?)<\/article>/i.exec(rawHtml);
  const articleHtml = artMatch ? artMatch[1] : rawHtml;
  const cleanedArt = articleHtml
    .replace(/<(script|style|noscript|svg)\b[^>]*>[\s\S]*?<\/\1>/gi, '')
    .replace(/<a\b[^>]*class=["'][^"']*headerlink[^"']*["'][^>]*>[\s\S]*?<\/a>/gi, '')
    .replace(/<div\b[^>]*class=["'][^"']*\bwarning-box\b[^"']*["'][^>]*>[\s\S]*$/gi, '');

  const headingMatch = /<(h[1-3])\b[^>]*>([\s\S]*?)<\/\1>/i.exec(cleanedArt);
  const headingText = headingMatch ? stripTags(headingMatch[2]) : '';
  let { chapter, title } = cleanChapterHeading(headingText || pageTitle, expectedChapter);

  const blockRegex = /<(h[1-3]|p|blockquote|li)\b[^>]*>([\s\S]*?)<\/\1>/gi;
  const paragraphs = [];
  let nextSlug = null;
  let m;
  let blockIdx = 0;

  while ((m = blockRegex.exec(cleanedArt)) !== null) {
    const tag = m[1].toLowerCase();
    const inner = m[2];
    blockIdx += 1;
    if (tag.startsWith('h')) continue;

    const textOnly = stripTags(inner);
    if (!textOnly) continue;

    // Detect Rentry prev/next link paragraphs (`3280 Life and Death`, `3282ss`, `<a href="https://rentry.co/...">`)
    const linkMatch = /<a\b[^>]*href=["']([^"']+)["'][^>]*>([\s\S]*?)<\/a>/i.exec(inner);
    if (linkMatch) {
      const href = linkMatch[1] || '';
      const linkText = stripTags(linkMatch[2]);
      const slugM = /(?:rentry\.(?:co|org)\/|^\/?)([A-Za-z0-9_-]+)\/?$/i.exec(href.trim());
      if (slugM && textOnly.length <= linkText.length + 4) {
        const slug = slugM[1];
        const numM = /^(\d+)/.exec(slug);
        const navNum = numM ? Number(numM[1]) : null;
        if (chapter !== null && navNum !== null && navNum > chapter) {
          nextSlug = slug;
        } else if (paragraphs.length > 0 && !nextSlug && chapter === null) {
          nextSlug = slug;
        }
        continue;
      }
    }
    if (/^\d+\s*ss$/i.test(textOnly)) {
      const slugNum = Number(/^(\d+)/.exec(textOnly)[1]);
      if (chapter === null || slugNum > chapter) {
        nextSlug = `${slugNum}ss`;
      }
      continue;
    }

    if (blockIdx <= 3 && chapter !== null && !title && textOnly.length < 120) {
      const subHeading = cleanChapterHeading(textOnly, chapter);
      if (subHeading.chapter === chapter && subHeading.title) {
        title = subHeading.title;
        continue;
      }
    }
    // Skip duplicate heading line repeated as a plain paragraph
    if (chapter !== null && title) {
      const normHead = `${chapter}${title}`.replace(/\W+/g, '').toLowerCase();
      const normTxt = textOnly.replace(/\W+/g, '').toLowerCase();
      if (normTxt === normHead) continue;
    }
    paragraphs.push(textOnly);
  }

  const wordCount = paragraphs.reduce((acc, p) => acc + p.split(/\s+/).filter(Boolean).length, 0);
  const published = paragraphs.length >= 3 && wordCount >= 80 && (Boolean(title) || paragraphs.length >= 8);
  const formattedText = published ? buildChapterTxtContent(chapter, title, paragraphs) : '';

  return {
    chapter,
    title,
    published,
    paragraphs,
    formattedText,
    paragraphCount: paragraphs.length,
    wordCount,
    nextSlug
  };
}

const MAX_PLAUSIBLE_CHAPTER = 5000;
const IGNORED_RECORD_RE = /(?:\bDEMO\b|\bstatus\b|Chapter\s*0*(?:888\d|999\d))/i;

export async function fetchHfMaxChapter(hfRepo = 'ausable14/DB') {
  const url = `https://huggingface.co/datasets/${hfRepo}/resolve/main/Shadow%20Slave/db.json?ts=${Date.now()}`;
  const res = await fetch(url, { headers: DEFAULT_HEADERS, cf: { cacheTtl: 0, cacheEverything: false } });
  if (!res.ok) {
    throw new Error(`HF db.json fetch failed: HTTP ${res.status}`);
  }
  const records = await res.json();
  return extractHfMaxChapter(records);
}

export function extractHfMaxChapter(records) {
  if (!Array.isArray(records)) return 0;

  let maxCh = 0;
  for (const r of records) {
    if (!r || typeof r !== 'object') continue;
    const role = String(r.role || '').toLowerCase();
    const orig = String(r.original_name || '');
    if (role === 'status' || IGNORED_RECORD_RE.test(orig)) continue;

    const isMedia =
      role === 'chapter_audio' ||
      role === 'audio' ||
      role === 'chapter_zip' ||
      /\.(opus|mp3|m4a|m4b|zip)$/i.test(orig);
    if (!isMedia) continue;

    if (Array.isArray(r.chapters)) {
      for (const c of r.chapters) {
        const n = Number(c);
        if (Number.isFinite(n) && n >= 1 && n < MAX_PLAUSIBLE_CHAPTER && n > maxCh) {
          maxCh = n;
        }
      }
    }
    const rng = /Chapters?\s*0*(\d+)(?:\s*[-–—]\s*0*(\d+))?/i.exec(orig);
    if (rng) {
      const a = Number(rng[1]);
      const b = Number(rng[2] || rng[1]);
      const hi = Math.max(a, b);
      if (Number.isFinite(hi) && hi >= 1 && hi < MAX_PLAUSIBLE_CHAPTER && hi > maxCh) {
        maxCh = hi;
      }
    }
  }
  return maxCh;
}

export async function probeRentryChapter(chapterNum, suffix = 'ss') {
  const slug = `${chapterNum}${suffix}`;
  for (const host of ['https://rentry.org', 'https://rentry.co']) {
    const url = `${host}/${slug}`;
    try {
      const res = await fetch(url, { headers: DEFAULT_HEADERS });
      if (res.status === 404) {
        return { url, slug, status: 404, published: false, paragraphs: [], formattedText: '', paragraphCount: 0, wordCount: 0 };
      }
      if (res.ok) {
        const parsed = parseRentryArticleHtml(await res.text(), chapterNum);
        return { url, slug, status: res.status, ...parsed };
      }
    } catch {
      // Try fallback mirror
    }
  }
  return { url: `https://rentry.org/${slug}`, slug, status: -1, published: false, paragraphs: [], formattedText: '', paragraphCount: 0, wordCount: 0 };
}

async function getActiveOrRecentDispatchState(env, ghRepo, workflowFile) {
  const ghHeaders = {
    Authorization: `Bearer ${env.GH_PAT}`,
    Accept: 'application/vnd.github+json',
    'User-Agent': 'ShadowSlaveRentryWatcher/1.0',
    'X-GitHub-Api-Version': '2022-11-28'
  };
  const runsUrl = `https://api.github.com/repos/${ghRepo}/actions/workflows/${encodeURIComponent(workflowFile)}/runs?per_page=5`;
  const runsRes = await fetch(runsUrl, { headers: ghHeaders });
  if (!runsRes.ok) {
    throw new Error(`GitHub workflow runs query failed: HTTP ${runsRes.status}`);
  }
  const data = await runsRes.json();
  const runs = Array.isArray(data?.workflow_runs) ? data.workflow_runs : [];
  const activeRun = runs.find((r) => r.status === 'queued' || r.status === 'in_progress' || r.status === 'waiting');
  if (activeRun) {
    return { busy: true, reason: `Run ${activeRun.id} already ${activeRun.status}`, activeRunId: activeRun.id };
  }
  const recentCompleted = runs.find((r) => {
    if (r.status !== 'completed' || r.conclusion !== 'success' || !r.updated_at) return false;
    const ageMs = Date.now() - Date.parse(r.updated_at);
    return Number.isFinite(ageMs) && ageMs >= 0 && ageMs < 180_000;
  });
  if (recentCompleted) {
    return { busy: true, reason: `Recent run ${recentCompleted.id} succeeded <3m ago; waiting for HF CDN`, activeRunId: recentCompleted.id };
  }
  return { busy: false };
}

async function dispatchWorkflow(env, ghRepo, workflowFile, nextChapter) {
  const ghHeaders = {
    Authorization: `Bearer ${env.GH_PAT}`,
    Accept: 'application/vnd.github+json',
    'Content-Type': 'application/json',
    'User-Agent': 'ShadowSlaveRentryWatcher/1.0',
    'X-GitHub-Api-Version': '2022-11-28'
  };
  const dispatchUrl = `https://api.github.com/repos/${ghRepo}/actions/workflows/${encodeURIComponent(workflowFile)}/dispatches`;
  const res = await fetch(dispatchUrl, {
    method: 'POST',
    headers: ghHeaders,
    body: JSON.stringify({
      ref: 'main',
      inputs: {
        start_chapter: String(nextChapter),
        upload_target: 'hf',
        chapters_per_zip: '50',
        upload_telegram: true,
        trigger_sync: true
      }
    })
  });
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`GitHub workflow_dispatch failed (${res.status}): ${errText.slice(0, 200)}`);
  }
  return true;
}

const LAST_RUN_CACHE_URL = 'https://watcher-lock.internal/ss-rentry/last-run';

async function readLastRunSnapshot(db, cache) {
  if (db) {
    try {
      const fromDb = await getWatcherMeta(db, 'last_run');
      if (fromDb) return fromDb;
    } catch {
      // fall through to edge cache
    }
  }
  if (!cache) return null;
  try {
    const res = await cache.match(new Request(LAST_RUN_CACHE_URL));
    if (!res) return null;
    return await res.json();
  } catch {
    return null;
  }
}

async function writeLastRunSnapshot(db, cache, snapshot) {
  if (db) {
    await setWatcherMeta(db, 'last_run', snapshot).catch(() => {});
  }
  if (cache) {
    await cache
      .put(
        new Request(LAST_RUN_CACHE_URL),
        new Response(JSON.stringify(snapshot), {
          headers: { 'Content-Type': 'application/json', 'Cache-Control': 'public, max-age=86400' }
        })
      )
      .catch(() => {});
  }
}

async function timingSafeTokenEqual(provided, expected) {
  const enc = new TextEncoder();
  const [aHash, bHash] = await Promise.all([
    crypto.subtle.digest('SHA-256', enc.encode(String(provided || ''))),
    crypto.subtle.digest('SHA-256', enc.encode(String(expected || '')))
  ]);
  const a = new Uint8Array(aHash);
  const b = new Uint8Array(bHash);
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

async function isAuthorizedRequest(request, env) {
  const expected = String(env?.WATCHER_ADMIN_TOKEN || env?.GH_PAT || '').trim();
  const auth = request.headers.get('authorization') || '';
  const provided = auth.replace(/^Bearer\s+/i, '').trim();
  if (!expected || !provided) return false;
  return await timingSafeTokenEqual(provided, expected);
}

async function publishNewChaptersSequence(env, startProbe, { suffix = 'ss', maxChapters = 5 } = {}) {
  const db = env?.WATCHER_DB;
  if (!db) return { skipped: true, reason: 'missing_watcher_db_binding', results: [] };

  const results = [];
  // 1. Retry any previously failed/partial chapters first
  const retries = await processPendingChapterRetries(env, db, (chNum) => probeRentryChapter(chNum, suffix), { limit: 3 });
  results.push(...retries);

  // 2. Publish newly detected chapter and walk sequential next chapters if a multi-chapter drop arrived
  let curProbe = startProbe;
  let walked = 0;
  while (curProbe?.published && walked < Math.max(1, Number(maxChapters) || 5)) {
    const pubRes = await publishChapterToTelegramAndTelegraph(env, db, curProbe);
    results.push(pubRes);
    walked += 1;

    const nextCh = Number(curProbe.chapter) + 1;
    if (!Number.isFinite(nextCh) || walked >= maxChapters) break;
    curProbe = await probeRentryChapter(nextCh, suffix);
  }

  return { skipped: false, results };
}

export async function runWatcherCycle(env, { dryRun = false, statusMode = false } = {}) {
  const hfRepo = env.HF_REPO || 'ausable14/DB';
  const ghRepo = env.GH_REPO || 'isn-123/Audio-upload';
  const workflowFile = env.GH_WORKFLOW_FILE || 'shadow_slave_rentry.yml';
  const suffix = env.RENTRY_SUFFIX || 'ss';
  const floorCh = Number(env.FLOOR_CHAPTER || '3263') || 3263;
  const cache = typeof caches !== 'undefined' ? caches.default : null;
  const db = env?.WATCHER_DB || null;

  const hfMaxChapter = await fetchHfMaxChapter(hfRepo);
  const nextChapter = Math.max(floorCh, hfMaxChapter + 1);
  const probe = await probeRentryChapter(nextChapter, suffix);
  const probeSummary = {
    url: probe.url,
    status: probe.status,
    title: probe.title || '',
    paragraphCount: probe.paragraphCount,
    wordCount: probe.wordCount
  };
  const lastRun = statusMode ? await readLastRunSnapshot(db, cache) : null;
  const statusExtras = statusMode
    ? {
        publishing: {
          telegramConfigured: Boolean(String(env.TELEGRAM_BOT_TOKEN || '').trim() && String(env.TELEGRAM_CHAT_ID || '').trim()),
          telegramChannel: env.TELEGRAM_CHANNEL_USERNAME || env.TELEGRAM_CHAT_ID || '',
          telegraphConfigured: Boolean(String(env.TELEGRAPH_ACCESS_TOKEN || '').trim()),
          ...(db ? await getPublishingStats(db).catch((e) => ({ storageBound: true, error: String(e?.message || e) })) : { storageBound: false })
        },
        discord: await getDiscordStatusSummary(env, db)
      }
    : {};

  let ghCheck;
  if (!env.GH_PAT) {
    ghCheck = { ok: false, busy: false, reason: 'missing_gh_pat', error: 'GH_PAT secret is missing' };
  } else {
    try {
      const ghState = await getActiveOrRecentDispatchState(env, ghRepo, workflowFile);
      ghCheck = { ok: true, ...ghState };
    } catch (err) {
      ghCheck = {
        ok: false,
        busy: false,
        reason: 'github_auth_error',
        error: String(err?.message || err)
      };
    }
  }

  if (!ghCheck.ok) {
    if (!dryRun) {
      throw new Error(ghCheck.error);
    }
    return {
      checkedAt: new Date().toISOString(),
      hfMaxChapter,
      nextChapter,
      published: Boolean(probe.published),
      dispatched: false,
      reason: ghCheck.reason,
      error: ghCheck.error,
      ghAuth: { ok: false, error: ghCheck.error },
      ...(lastRun ? { lastRun } : {}),
      probe: probeSummary,
      ...statusExtras
    };
  }

  if (!probe.published) {
    return {
      checkedAt: new Date().toISOString(),
      hfMaxChapter,
      nextChapter,
      published: false,
      dispatched: false,
      ghAuth: { ok: true },
      ...(lastRun ? { lastRun } : {}),
      probe: probeSummary,
      ...statusExtras
    };
  }

  if (ghCheck.busy) {
    return {
      checkedAt: new Date().toISOString(),
      hfMaxChapter,
      nextChapter,
      published: true,
      dispatched: false,
      reason: ghCheck.reason,
      activeRunId: ghCheck.activeRunId,
      ghAuth: { ok: true },
      ...(lastRun ? { lastRun } : {}),
      probe: probeSummary,
      ...statusExtras
    };
  }

  // Short Edge Cache lock prevents rapid duplicate checks before GitHub API lists the new queued run
  const lockReq = new Request(`https://watcher-lock.internal/ss-rentry/${nextChapter}`);
  if (cache) {
    const hit = await cache.match(lockReq);
    if (hit) {
      return {
        checkedAt: new Date().toISOString(),
        hfMaxChapter,
        nextChapter,
        published: true,
        dispatched: false,
        reason: 'edge_cooldown_active',
        ghAuth: { ok: true },
        ...(lastRun ? { lastRun } : {}),
        probe: probeSummary,
        ...statusExtras
      };
    }
  }

  if (dryRun) {
    return {
      checkedAt: new Date().toISOString(),
      hfMaxChapter,
      nextChapter,
      published: true,
      dispatched: false,
      reason: statusMode ? 'read_only_status' : 'dry_run',
      ghAuth: { ok: true },
      ...(lastRun ? { lastRun } : {}),
      probe: probeSummary,
      ...statusExtras
    };
  }

  await dispatchWorkflow(env, ghRepo, workflowFile, nextChapter);
  if (cache) {
    await cache.put(
      lockReq,
      new Response('1', { headers: { 'Cache-Control': 'public, max-age=600' } })
    ).catch(() => {});
  }

  return {
    checkedAt: new Date().toISOString(),
    hfMaxChapter,
    nextChapter,
    published: true,
    dispatched: true,
    workflow: workflowFile,
    ghAuth: { ok: true },
    probe: { url: probe.url, title: probe.title || '', wordCount: probe.wordCount }
  };
}

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload, null, 2), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' }
  });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (request.method === 'GET' && (url.pathname === '/' || url.pathname === '/status')) {
      const result = await runWatcherCycle(env, { dryRun: true, statusMode: true });
      return jsonResponse(result, 200);
    }

    if (request.method === 'POST' && url.pathname === '/check') {
      if (!(await isAuthorizedRequest(request, env))) {
        return jsonResponse({ error: 'Unauthorized' }, 401);
      }
      const dryRun = url.searchParams.get('dry') === '1';
      const result = await runWatcherCycle(env, { dryRun, statusMode: false });
      return jsonResponse(result, 200);
    }

    if (request.method === 'POST' && url.pathname === '/admin/telegraph/init') {
      if (!(await isAuthorizedRequest(request, env))) {
        return jsonResponse({ error: 'Unauthorized' }, 401);
      }
      const force = url.searchParams.get('force') === '1';
      if (env.TELEGRAPH_ACCESS_TOKEN && !force) {
        return jsonResponse({ ok: true, alreadyConfigured: true });
      }
      const account = await createTelegraphAccount(env, {
        shortName: 'ShadowSlave',
        authorName: env.TELEGRAPH_AUTHOR_NAME || 'Shadow Slave',
        authorUrl: env.TELEGRAM_CHANNEL_USERNAME
          ? `https://t.me/${String(env.TELEGRAM_CHANNEL_USERNAME).replace(/^@/, '')}`
          : 'https://t.me/NS_Shadow_Slave'
      });
      return jsonResponse({ ok: true, account }, 200);
    }

    if (request.method === 'POST' && url.pathname === '/admin/publish-chapter') {
      if (!(await isAuthorizedRequest(request, env))) {
        return jsonResponse({ error: 'Unauthorized' }, 401);
      }
      const chParam = Number(url.searchParams.get('chapter'));
      if (!Number.isFinite(chParam) || chParam < 1) {
        return jsonResponse({ error: 'Provide ?chapter=<number>' }, 400);
      }
      const force = url.searchParams.get('force') === '1';
      const dryRun = url.searchParams.get('dry') === '1';
      const suffix = env.RENTRY_SUFFIX || 'ss';
      const probe = await probeRentryChapter(chParam, suffix);
      const res = await publishChapterToTelegramAndTelegraph(env, env?.WATCHER_DB || null, probe, { force, dryRun });
      return jsonResponse(res, res.ok || res.skipped ? 200 : 502);
    }

    if (request.method === 'POST' && url.pathname === '/admin/discord-check') {
      if (!(await isAuthorizedRequest(request, env))) {
        return jsonResponse({ error: 'Unauthorized' }, 401);
      }
      const dryRun = url.searchParams.get('dry') === '1';
      const res = await runDiscordForwarderCycle(env, env?.WATCHER_DB || null, { dryRun });
      return jsonResponse(res, 200);
    }

    return jsonResponse({ service: 'shadow-slave-rentry-watcher', statusPath: '/status' }, 404);
  },

  async scheduled(_event, env, ctx) {
    const cache = typeof caches !== 'undefined' ? caches.default : null;
    const db = env?.WATCHER_DB || null;
    const suffix = env.RENTRY_SUFFIX || 'ss';
    const hfRepo = env.HF_REPO || 'ausable14/DB';
    const floorCh = Number(env.FLOOR_CHAPTER || '3263') || 3263;
    const maxPublish = Number(env.MAX_PUBLISH_PER_CYCLE || '5') || 5;

    const task = (async () => {
      const snapshot = {
        ranAt: new Date().toISOString(),
        ok: true,
        nextChapter: null,
        published: false,
        dispatched: false,
        reason: '',
        publishing: null,
        discord: null
      };

      // 1. Existing Rentry -> GitHub Actions audiobook dispatch (preserved intact)
      try {
        const res = await runWatcherCycle(env, { dryRun: false, statusMode: false });
        snapshot.ranAt = res.checkedAt;
        snapshot.nextChapter = res.nextChapter;
        snapshot.published = res.published;
        snapshot.dispatched = res.dispatched;
        snapshot.reason = res.reason || (res.dispatched ? 'dispatched' : 'not_published');
      } catch (err) {
        const msg = String(err?.message || err);
        snapshot.ok = false;
        snapshot.error = msg;
        console.error(JSON.stringify({ event: 'scheduled_watcher_error', error: msg }));
      }

      // 2. Independent TXT + Telegraph publishing pipeline (runs even if GH dispatch errored)
      try {
        let startCh = snapshot.nextChapter;
        if (!startCh) {
          const maxHf = await fetchHfMaxChapter(hfRepo);
          startCh = Math.max(floorCh, maxHf + 1);
          snapshot.nextChapter = startCh;
        }
        const pubProbe = await probeRentryChapter(startCh, suffix);
        const pubOut = await publishNewChaptersSequence(env, pubProbe, { suffix, maxChapters: maxPublish });
        snapshot.publishing = {
          skipped: pubOut.skipped,
          processed: pubOut.results.length,
          uploaded: pubOut.results.filter((r) => r?.didTxt).length,
          telegraphCreated: pubOut.results.filter((r) => r?.didTelegraph).length,
          errors: pubOut.results.filter((r) => r && !r.ok && !r.skipped).length
        };
      } catch (err) {
        const msg = String(err?.message || err);
        snapshot.publishing = { error: msg };
        console.error(JSON.stringify({ event: 'scheduled_publishing_error', error: msg }));
      }

      // 3. Independent Discord-to-Telegram forwarder (never disrupts chapter watching)
      try {
        const discOut = await runDiscordForwarderCycle(env, db, { dryRun: false });
        snapshot.discord = discOut.enabled
          ? {
              enabled: true,
              forwarded: discOut.forwarded,
              retried: discOut.retried,
              failed: discOut.failed
            }
          : { enabled: false, reason: discOut.reason };
      } catch (err) {
        const msg = String(err?.message || err);
        snapshot.discord = { error: msg };
        console.error(JSON.stringify({ event: 'scheduled_discord_error', error: msg }));
      }

      await writeLastRunSnapshot(db, cache, snapshot);
    })();

    if (ctx?.waitUntil) {
      ctx.waitUntil(task);
    } else {
      await task;
    }
  }
};
