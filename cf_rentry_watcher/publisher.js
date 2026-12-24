/**
 * Chapter TXT uploader and Telegraph publisher for shadow-slave-rentry-watcher.
 * Keeps existing Rentry audio workflow untouched while adding persistent,
 * idempotent Telegram TXT attachment delivery and Telegraph online publishing.
 */

import {
  getPublishedChapter,
  listPendingChapterRetries,
  updateChapterPublishState,
  upsertChapterDraft
} from './db.js';

const MAX_RETRIES = 6;
const TELEGRAPH_SAFE_NODE_BYTES = 58_000;
const TELEGRAM_CAPTION_LIMIT = 1024;
const TELEGRAM_MESSAGE_LIMIT = 4096;

export function escapeHtml(input) {
  return String(input || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

export function sanitizeFilenamePart(input) {
  return String(input || '')
    .replace(/[\\/:*?"<>|]+/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function buildChapterFilename(chapterNumber, title = '') {
  const num = Number(chapterNumber);
  const cleanTitle = sanitizeFilenamePart(title);
  return cleanTitle ? `${num} - ${cleanTitle}.txt` : `${num}.txt`;
}

export function buildChapterHeading(chapterNumber, title = '') {
  const num = Number(chapterNumber);
  const cleanTitle = String(title || '').replace(/\s+/g, ' ').trim();
  return cleanTitle ? `Chapter ${num}: ${cleanTitle}` : `Chapter ${num}`;
}

export function buildTelegraphTitle(chapterNumber, title = '') {
  const num = Number(chapterNumber);
  const cleanTitle = String(title || '')
    .replace(/\s+/g, ' ')
    .trim();
  return cleanTitle ? `${num} ${cleanTitle}` : `Chapter ${num}`;
}

export function buildChapterTxtContent(chapterNumber, title, paragraphs) {
  const heading = buildChapterHeading(chapterNumber, title);
  const cleanParas = (Array.isArray(paragraphs) ? paragraphs : [])
    .map((p) => String(p || '').replace(/\r\n/g, '\n').trim())
    .filter(Boolean);
  return `${heading}\n\n${cleanParas.join('\n\n')}\n`;
}

export function buildTelegraphNodes(paragraphs, maxBytes = TELEGRAPH_SAFE_NODE_BYTES) {
  const encoder = new TextEncoder();
  const nodes = [];
  let bytesUsed = 2; // '[' and ']'
  let truncated = false;

  for (const raw of Array.isArray(paragraphs) ? paragraphs : []) {
    const p = String(raw || '').trim();
    if (!p) continue;
    const node = { tag: 'p', children: [p] };
    const nodeBytes = encoder.encode(JSON.stringify(node)).length + (nodes.length > 0 ? 1 : 0);
    if (bytesUsed + nodeBytes > maxBytes) {
      truncated = true;
      break;
    }
    nodes.push(node);
    bytesUsed += nodeBytes;
  }

  if (truncated) {
    nodes.push({
      tag: 'p',
      children: ['[Chapter truncated due to Telegraph 64 KB limit. Download the attached .txt file for the complete chapter.]']
    });
  }
  return { nodes, truncated };
}

export function buildTelegramChapterCaption({
  chapterNumber,
  title = '',
  filename = '',
  telegraphUrl = '',
  telegraphPending = false
}) {
  const heading = escapeHtml(buildChapterHeading(chapterNumber, title));
  const safeFile = escapeHtml(filename || buildChapterFilename(chapterNumber, title));
  const lines = [`<b>${heading}</b>`, ''];

  if (telegraphUrl) {
    const safeUrl = escapeHtml(telegraphUrl);
    lines.push('Read Online:', `<a href="${safeUrl}">${safeUrl}</a>`, '');
  } else if (telegraphPending) {
    lines.push('Read Online:', '<i>Pending Telegraph publish retry...</i>', '');
  }

  lines.push('Attachment:', `"${safeFile}"`);
  const caption = lines.join('\n');
  return caption.length <= TELEGRAM_CAPTION_LIMIT
    ? caption
    : caption.slice(0, TELEGRAM_CAPTION_LIMIT - 3) + '...';
}

export function computeNextRetryIso(retryCount, nowMs = Date.now()) {
  const expMinutes = Math.min(60, 5 * Math.pow(2, Math.max(0, Number(retryCount) - 1)));
  return new Date(nowMs + expMinutes * 60_000).toISOString();
}

export async function sleep(ms) {
  if (ms <= 0) return;
  await new Promise((resolve) => setTimeout(resolve, ms));
}

export async function fetchWithRetry(url, init = {}, { attempts = 3, baseDelayMs = 400 } = {}) {
  let lastError = null;
  for (let i = 0; i < attempts; i += 1) {
    try {
      const res = await fetch(url, init);
      if (res.status === 429 || (res.status >= 500 && res.status <= 599)) {
        const retryHeader = res.headers.get('retry-after');
        let waitMs = baseDelayMs * Math.pow(2, i);
        if (retryHeader) {
          const parsedSec = Number(retryHeader);
          if (Number.isFinite(parsedSec) && parsedSec > 0) {
            waitMs = Math.min(4000, parsedSec * 1000);
          }
        }
        if (res.status === 429) {
          try {
            const clone = res.clone();
            const body = await clone.json();
            const tgWait = Number(body?.parameters?.retry_after);
            if (Number.isFinite(tgWait) && tgWait > 0) {
              waitMs = Math.min(4000, tgWait * 1000);
            }
          } catch {
            // ignore non-json 429 bodies
          }
        }
        lastError = new Error(`HTTP ${res.status} from ${url}`);
        if (i < attempts - 1) {
          await sleep(waitMs);
          continue;
        }
      }
      return res;
    } catch (err) {
      lastError = err;
      if (i < attempts - 1) {
        await sleep(baseDelayMs * Math.pow(2, i));
        continue;
      }
    }
  }
  throw lastError || new Error(`Request failed: ${url}`);
}

export function getTelegraphApiBase(env) {
  return String(env?.TELEGRAPH_API_BASE || 'https://api.telegra.ph').replace(/\/+$/, '');
}

export async function createTelegraphAccount(env, { shortName = 'ShadowSlave', authorName = 'Shadow Slave', authorUrl = 'https://t.me/NS_Shadow_Slave' } = {}) {
  const apiBase = getTelegraphApiBase(env);
  const res = await fetchWithRetry(`${apiBase}/createAccount`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      short_name: String(shortName).slice(0, 32),
      author_name: String(authorName).slice(0, 128),
      author_url: String(authorUrl || '').slice(0, 512)
    })
  });
  const data = await res.json();
  if (!res.ok || !data?.ok || !data?.result?.access_token) {
    throw new Error(`Telegraph createAccount failed: ${data?.error || `HTTP ${res.status}`}`);
  }
  return data.result;
}

export async function publishToTelegraph(env, { chapterNumber, title = '', paragraphs = [] }) {
  const accessToken = String(env?.TELEGRAPH_ACCESS_TOKEN || '').trim();
  if (!accessToken) {
    throw new Error('Missing TELEGRAPH_ACCESS_TOKEN secret');
  }
  const apiBase = getTelegraphApiBase(env);
  const authorName = String(env?.TELEGRAPH_AUTHOR_NAME || 'Shadow Slave').trim();
  const pageTitle = buildTelegraphTitle(chapterNumber, title);
  const { nodes, truncated } = buildTelegraphNodes(paragraphs);
  if (nodes.length === 0) {
    throw new Error(`Cannot publish Chapter ${chapterNumber} to Telegraph: empty content`);
  }

  const res = await fetchWithRetry(`${apiBase}/createPage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      access_token: accessToken,
      title: pageTitle,
      author_name: authorName,
      author_url: env?.TELEGRAM_CHANNEL_USERNAME
        ? `https://t.me/${String(env.TELEGRAM_CHANNEL_USERNAME).replace(/^@/, '')}`
        : undefined,
      content: nodes,
      return_content: false
    })
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok || !data?.result?.url) {
    throw new Error(`Telegraph createPage failed: ${data?.error || `HTTP ${res.status}`}`);
  }

  return {
    url: data.result.url,
    path: data.result.path || '',
    title: data.result.title || pageTitle,
    truncated
  };
}

function getTelegramTarget(env) {
  const token = String(env?.TELEGRAM_BOT_TOKEN || '').trim();
  const chatId = String(env?.TELEGRAM_CHAT_ID || '').trim();
  if (!token || !chatId) {
    throw new Error('Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID');
  }
  return { token, chatId };
}

export async function sendTelegramDocument(env, { filename, contentBytes, caption = '', mimeType = 'text/plain; charset=utf-8', replyToMessageId = null }) {
  const { token, chatId } = getTelegramTarget(env);
  const form = new FormData();
  form.append('chat_id', chatId);
  form.append('document', new Blob([contentBytes], { type: mimeType }), filename);
  if (caption) {
    form.append('caption', caption.slice(0, TELEGRAM_CAPTION_LIMIT));
    form.append('parse_mode', 'HTML');
  }
  if (replyToMessageId) {
    form.append('reply_to_message_id', String(replyToMessageId));
  }

  const res = await fetchWithRetry(`https://api.telegram.org/bot${token}/sendDocument`, {
    method: 'POST',
    body: form
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok) {
    throw new Error(`Telegram sendDocument failed: ${data?.description || `HTTP ${res.status}`}`);
  }
  return { messageId: data?.result?.message_id ?? null };
}

export async function sendTelegramPhoto(env, { filename, contentBytes, caption = '', mimeType = 'image/jpeg', replyToMessageId = null }) {
  const { token, chatId } = getTelegramTarget(env);
  const form = new FormData();
  form.append('chat_id', chatId);
  form.append('photo', new Blob([contentBytes], { type: mimeType }), filename);
  if (caption) {
    form.append('caption', caption.slice(0, TELEGRAM_CAPTION_LIMIT));
    form.append('parse_mode', 'HTML');
  }
  if (replyToMessageId) {
    form.append('reply_to_message_id', String(replyToMessageId));
  }

  const res = await fetchWithRetry(`https://api.telegram.org/bot${token}/sendPhoto`, {
    method: 'POST',
    body: form
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok) {
    throw new Error(`Telegram sendPhoto failed: ${data?.description || `HTTP ${res.status}`}`);
  }
  return { messageId: data?.result?.message_id ?? null };
}

export async function sendTelegramText(env, { text, disableWebPagePreview = false, replyToMessageId = null }) {
  const { token, chatId } = getTelegramTarget(env);
  const payload = {
    chat_id: chatId,
    text: String(text || '').slice(0, TELEGRAM_MESSAGE_LIMIT),
    parse_mode: 'HTML',
    disable_web_page_preview: Boolean(disableWebPagePreview)
  };
  if (replyToMessageId) {
    payload.reply_to_message_id = Number(replyToMessageId);
  }
  const res = await fetchWithRetry(`https://api.telegram.org/bot${token}/sendMessage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok) {
    throw new Error(`Telegram sendMessage failed: ${data?.description || `HTTP ${res.status}`}`);
  }
  return { messageId: data?.result?.message_id ?? null };
}

export async function editTelegramMessageCaption(env, { messageId, caption }) {
  const { token, chatId } = getTelegramTarget(env);
  const res = await fetchWithRetry(`https://api.telegram.org/bot${token}/editMessageCaption`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      chat_id: chatId,
      message_id: Number(messageId),
      caption: String(caption || '').slice(0, TELEGRAM_CAPTION_LIMIT),
      parse_mode: 'HTML'
    })
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data?.ok) {
    const desc = String(data?.description || `HTTP ${res.status}`);
    if (/message is not modified/i.test(desc)) {
      return { ok: true, unchanged: true };
    }
    throw new Error(`Telegram editMessageCaption failed: ${desc}`);
  }
  return { ok: true };
}

export async function publishChapterToTelegramAndTelegraph(
  env,
  db,
  parsedChapter,
  { force = false, dryRun = false } = {}
) {
  const chapterNumber = Number(parsedChapter?.chapter);
  if (!Number.isFinite(chapterNumber) || chapterNumber < 1) {
    return { ok: false, skipped: true, reason: 'invalid_chapter_number' };
  }
  if (!parsedChapter?.published || !Array.isArray(parsedChapter.paragraphs) || parsedChapter.paragraphs.length === 0) {
    return { ok: false, skipped: true, reason: 'chapter_not_published' };
  }

  const hasTg = Boolean(String(env?.TELEGRAM_BOT_TOKEN || '').trim() && String(env?.TELEGRAM_CHAT_ID || '').trim());
  const hasTelegraph = Boolean(String(env?.TELEGRAPH_ACCESS_TOKEN || '').trim());
  if (!hasTg && !hasTelegraph) {
    return { ok: false, skipped: true, reason: 'publishing_credentials_missing' };
  }

  const title = String(parsedChapter.title || '').trim();
  const filename = buildChapterFilename(chapterNumber, title);
  const txtContent = buildChapterTxtContent(chapterNumber, title, parsedChapter.paragraphs);
  const txtBytes = new TextEncoder().encode(txtContent);

  if (dryRun) {
    const existing = db ? await getPublishedChapter(db, chapterNumber) : null;
    return {
      ok: true,
      dryRun: true,
      chapter: chapterNumber,
      title,
      filename,
      txtBytes: txtBytes.byteLength,
      alreadyTxtUploaded: existing?.txt_status === 'uploaded',
      alreadyTelegraphPublished: existing?.telegraph_status === 'published',
      telegraphUrl: existing?.telegraph_url || ''
    };
  }

  if (!db) {
    return { ok: false, skipped: true, reason: 'missing_watcher_db_binding' };
  }

  let rec = await upsertChapterDraft(db, {
    chapterNumber,
    title,
    sourceUrl: parsedChapter.url || '',
    wordCount: parsedChapter.wordCount || 0,
    txtFilename: filename
  });

  if (
    !force &&
    (!hasTelegraph || rec.telegraph_status === 'published') &&
    (!hasTg || rec.txt_status === 'uploaded') &&
    (!hasTg || !hasTelegraph || rec.caption_synced === 1)
  ) {
    return {
      ok: true,
      skipped: true,
      reason: 'already_published',
      chapter: chapterNumber,
      filename: rec.txt_filename || filename,
      telegraphUrl: rec.telegraph_url || '',
      telegramMessageId: rec.telegram_message_id ?? null
    };
  }

  const errors = [];
  let telegraphUrl = rec.telegraph_url || '';
  let telegraphPath = rec.telegraph_path || '';
  let telegraphStatus = rec.telegraph_status || 'pending';
  let txtStatus = rec.txt_status || 'pending';
  let telegramMessageId = rec.telegram_message_id ?? null;
  let captionSynced = Number(rec.caption_synced || 0);
  let didTelegraph = false;
  let didTxt = false;

  // Step 1: Publish to Telegraph first so the single Telegram post can include the link immediately.
  if (hasTelegraph && (force || telegraphStatus !== 'published')) {
    try {
      const tgPage = await publishToTelegraph(env, {
        chapterNumber,
        title,
        paragraphs: parsedChapter.paragraphs
      });
      telegraphUrl = tgPage.url;
      telegraphPath = tgPage.path;
      telegraphStatus = 'published';
      didTelegraph = true;
      rec = await updateChapterPublishState(db, chapterNumber, {
        telegraph_url: telegraphUrl,
        telegraph_path: telegraphPath,
        telegraph_status: 'published',
        caption_synced: 0
      });
      captionSynced = 0;
    } catch (err) {
      const msg = String(err?.message || err);
      errors.push(`telegraph: ${msg}`);
      telegraphStatus = 'pending_retry';
      await updateChapterPublishState(db, chapterNumber, { telegraph_status: 'pending_retry' });
    }
  }

  // Step 2: Upload .txt attachment to Telegram (never loses the chapter even if Telegraph failed).
  if (hasTg && (force || txtStatus !== 'uploaded')) {
    const caption = buildTelegramChapterCaption({
      chapterNumber,
      title,
      filename,
      telegraphUrl,
      telegraphPending: hasTelegraph && !telegraphUrl
    });
    try {
      const sent = await sendTelegramDocument(env, {
        filename,
        contentBytes: txtBytes,
        caption
      });
      txtStatus = 'uploaded';
      telegramMessageId = sent.messageId;
      captionSynced = telegraphUrl ? 1 : 0;
      didTxt = true;
      rec = await updateChapterPublishState(db, chapterNumber, {
        txt_filename: filename,
        txt_status: 'uploaded',
        telegram_message_id: telegramMessageId,
        caption_synced: captionSynced
      });
    } catch (err) {
      const msg = String(err?.message || err);
      errors.push(`telegram_txt: ${msg}`);
      txtStatus = 'pending_retry';
      await updateChapterPublishState(db, chapterNumber, { txt_status: 'pending_retry' });
    }
  }

  // Step 3: If Telegraph succeeded on a later retry after TXT upload, sync the Telegram caption/link.
  if (hasTg && txtStatus === 'uploaded' && telegraphUrl && captionSynced === 0) {
    const fullCaption = buildTelegramChapterCaption({
      chapterNumber,
      title,
      filename,
      telegraphUrl
    });
    try {
      if (telegramMessageId) {
        await editTelegramMessageCaption(env, { messageId: telegramMessageId, caption: fullCaption });
      } else {
        await sendTelegramText(env, { text: fullCaption });
      }
      captionSynced = 1;
      await updateChapterPublishState(db, chapterNumber, { caption_synced: 1 });
    } catch (err) {
      // Fallback: post a compact link message so the online URL is still delivered
      try {
        await sendTelegramText(env, {
          text: fullCaption,
          replyToMessageId: telegramMessageId || null
        });
        captionSynced = 1;
        await updateChapterPublishState(db, chapterNumber, { caption_synced: 1 });
      } catch (err2) {
        errors.push(`telegram_caption_sync: ${String(err2?.message || err2)} (edit err: ${String(err?.message || err)})`);
      }
    }
  }

  if (errors.length > 0) {
    const nextRetryCount = Number(rec.retry_count || 0) + 1;
    const maxedOut = nextRetryCount >= MAX_RETRIES;
    const finalTxtStatus = txtStatus === 'pending_retry' && maxedOut ? 'failed' : txtStatus;
    const finalTgStatus = telegraphStatus === 'pending_retry' && maxedOut ? 'failed' : telegraphStatus;
    await updateChapterPublishState(db, chapterNumber, {
      txt_status: finalTxtStatus,
      telegraph_status: finalTgStatus,
      retry_count: nextRetryCount,
      next_retry_at: maxedOut ? '' : computeNextRetryIso(nextRetryCount),
      last_error: errors.join(' | ').slice(0, 500)
    });
    console.error(
      JSON.stringify({
        event: 'chapter_publish_partial_or_failed',
        chapter: chapterNumber,
        didTelegraph,
        didTxt,
        retryCount: nextRetryCount,
        maxedOut,
        errors
      })
    );
    return {
      ok: false,
      chapter: chapterNumber,
      filename,
      telegraphUrl,
      telegraphStatus: finalTgStatus,
      txtStatus: finalTxtStatus,
      telegramMessageId,
      errors
    };
  }

  await updateChapterPublishState(db, chapterNumber, {
    retry_count: 0,
    next_retry_at: '',
    last_error: ''
  });
  console.log(
    JSON.stringify({
      event: 'chapter_published',
      chapter: chapterNumber,
      filename,
      didTelegraph,
      didTxt,
      telegraphUrl,
      telegramMessageId
    })
  );
  return {
    ok: true,
    skipped: false,
    chapter: chapterNumber,
    filename,
    telegraphUrl,
    telegraphStatus,
    txtStatus,
    telegramMessageId,
    didTelegraph,
    didTxt
  };
}

export async function processPendingChapterRetries(env, db, probeChapterFn, { limit = 3 } = {}) {
  if (!db) return [];
  const pending = await listPendingChapterRetries(db, new Date().toISOString(), limit);
  const results = [];
  for (const row of pending) {
    try {
      const parsed = await probeChapterFn(Number(row.chapter_number));
      if (!parsed?.published) continue;
      const res = await publishChapterToTelegramAndTelegraph(env, db, parsed);
      results.push(res);
    } catch (err) {
      console.error(
        JSON.stringify({
          event: 'chapter_retry_error',
          chapter: row.chapter_number,
          error: String(err?.message || err)
        })
      );
      results.push({ ok: false, chapter: row.chapter_number, error: String(err?.message || err) });
    }
  }
  return results;
}
