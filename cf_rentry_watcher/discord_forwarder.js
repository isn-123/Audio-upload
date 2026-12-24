/**
 * Independent Discord-to-Telegram message forwarder for shadow-slave-rentry-watcher.
 * Uses only the official Discord Bot REST API (no user tokens or self-bots), persists
 * per-channel cursors and message IDs in D1 so historical messages are skipped and
 * duplicates are prevented, and isolates all failures from chapter watching.
 */

import {
  getDiscordChannel,
  getDiscordStats,
  insertDiscordMessageIfAbsent,
  listPendingDiscordRetries,
  updateDiscordMessageState,
  upsertDiscordChannel
} from './db.js';
import {
  computeNextRetryIso,
  escapeHtml,
  fetchWithRetry,
  sendTelegramDocument,
  sendTelegramPhoto,
  sendTelegramText
} from './publisher.js';

export const DEFAULT_DISCORD_GUILD_ID = '982182985862377522';
export const DEFAULT_DISCORD_CHANNELS = [
  { id: '982237628168540210', enabled: true },
  { id: '982238059359797278', enabled: true },
  { id: '1541500699492487238', enabled: true }
];

const DISCORD_API_BASE = 'https://discord.com/api/v10';
const DISCORD_UA = 'DiscordBot (https://github.com/isn-123/Audio-upload, 1.0)';
const MAX_DISCORD_RETRIES = 5;
const MAX_WORKER_ATTACHMENT_BYTES = 20 * 1024 * 1024; // Keep well under Worker 128 MB RAM limit
const TELEGRAM_PHOTO_MAX_BYTES = 10 * 1024 * 1024;
const TELEGRAM_CAPTION_LIMIT = 1024;
const TELEGRAM_MESSAGE_LIMIT = 4096;

export function parseDiscordChannelsConfig(env) {
  const raw = env?.DISCORD_CHANNELS;
  if (!raw || !String(raw).trim()) {
    return DEFAULT_DISCORD_CHANNELS.map((c) => ({ ...c }));
  }
  const str = String(raw).trim();
  try {
    const parsed = JSON.parse(str);
    if (Array.isArray(parsed)) {
      const out = [];
      for (const item of parsed) {
        if (typeof item === 'string' && /^\d+$/.test(item.trim())) {
          out.push({ id: item.trim(), enabled: true, label: '' });
        } else if (item && typeof item === 'object' && /^\d+$/.test(String(item.id || '').trim())) {
          out.push({
            id: String(item.id).trim(),
            enabled: item.enabled !== false,
            label: String(item.label || '').trim()
          });
        }
      }
      if (out.length > 0) return out;
    }
  } catch {
    const parts = str
      .split(',')
      .map((s) => s.trim())
      .filter((s) => /^\d+$/.test(s));
    if (parts.length > 0) {
      return parts.map((id) => ({ id, enabled: true, label: '' }));
    }
  }
  return DEFAULT_DISCORD_CHANNELS.map((c) => ({ ...c }));
}

export function compareSnowflakes(a, b) {
  try {
    const ba = BigInt(String(a || '0'));
    const bb = BigInt(String(b || '0'));
    return ba < bb ? -1 : ba > bb ? 1 : 0;
  } catch {
    return String(a || '').localeCompare(String(b || ''));
  }
}

export function discordMarkdownToTelegramHtml(input) {
  const src = String(input || '').replace(/\r\n/g, '\n');
  if (!src) return '';

  // Stash fenced and inline code blocks before escaping/formatting prose
  const codeTokens = [];
  let text = src.replace(/```(?:[a-zA-Z0-9_+-]*\n)?([\s\S]*?)```/g, (_, body) => {
    const idx = codeTokens.length;
    codeTokens.push(`<pre>${escapeHtml(body.replace(/\n$/, ''))}</pre>`);
    return `\u0000CODE${idx}\u0000`;
  });
  text = text.replace(/`([^`\n]+)`/g, (_, body) => {
    const idx = codeTokens.length;
    codeTokens.push(`<code>${escapeHtml(body)}</code>`);
    return `\u0000CODE${idx}\u0000`;
  });

  // Escape HTML first, then convert safe markdown constructs
  text = escapeHtml(text);
  text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
    return `<a href="${url}">${label}</a>`;
  });
  text = text.replace(/\*\*([\s\S]+?)\*\*/g, '<b>$1</b>');
  text = text.replace(/__([\s\S]+?)__/g, '<u>$1</u>');
  text = text.replace(/~~([\s\S]+?)~~/g, '<s>$1</s>');
  text = text.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<i>$2</i>');

  return text.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeTokens[Number(idx)] || '');
}

export function isImageAttachment(att) {
  const ct = String(att?.content_type || '').toLowerCase();
  const fn = String(att?.filename || '').toLowerCase();
  if (ct === 'image/gif' || fn.endsWith('.gif')) return false; // GIFs preserve animation via sendDocument
  return (
    ct.startsWith('image/') ||
    /\.(png|jpe?g|webp)$/i.test(fn)
  );
}

export function formatDiscordMessageHtml({
  channelName = '',
  channelId = '',
  authorName = '',
  content = '',
  embeds = [],
  attachmentNotes = []
}) {
  const srcLabel = channelName ? `#${channelName.replace(/^#/, '')}` : `#${channelId}`;
  const headerParts = [`<b>${escapeHtml(srcLabel)}</b>`];
  if (authorName) {
    headerParts.push(`<i>${escapeHtml(authorName)}</i>`);
  }
  const sections = [headerParts.join(' · ')];

  const bodyHtml = discordMarkdownToTelegramHtml(content).trim();
  if (bodyHtml) {
    sections.push(bodyHtml);
  }

  for (const emb of Array.isArray(embeds) ? embeds : []) {
    if (!emb || typeof emb !== 'object') continue;
    const eLines = [];
    if (emb.title && emb.url && /^https?:\/\//i.test(String(emb.url))) {
      eLines.push(`<a href="${escapeHtml(emb.url)}">${escapeHtml(emb.title)}</a>`);
    } else if (emb.title) {
      eLines.push(`<b>${escapeHtml(emb.title)}</b>`);
    }
    if (emb.description) {
      eLines.push(discordMarkdownToTelegramHtml(String(emb.description).slice(0, 600)));
    } else if (!emb.title && emb.url && /^https?:\/\//i.test(String(emb.url))) {
      eLines.push(escapeHtml(emb.url));
    }
    if (eLines.length > 0) {
      sections.push(eLines.join('\n'));
    }
  }

  if (Array.isArray(attachmentNotes) && attachmentNotes.length > 0) {
    sections.push(attachmentNotes.map((n) => `<i>${escapeHtml(n)}</i>`).join('\n'));
  }

  return sections.join('\n\n').trim();
}

function getDiscordAuthorName(msg) {
  return (
    msg?.member?.nick ||
    msg?.author?.global_name ||
    msg?.author?.username ||
    'Unknown'
  );
}

async function discordApiGet(path, botToken) {
  const url = `${DISCORD_API_BASE}${path}`;
  const res = await fetchWithRetry(
    url,
    {
      method: 'GET',
      headers: {
        Authorization: `Bot ${botToken}`,
        'User-Agent': DISCORD_UA,
        Accept: 'application/json'
      }
    },
    { attempts: 2, baseDelayMs: 600 }
  );

  if (res.status === 401 || res.status === 403 || res.status === 404) {
    const errText = await res.text().catch(() => '');
    const err = new Error(`Discord API HTTP ${res.status} on ${path}: ${errText.slice(0, 160)}`);
    err.status = res.status;
    err.fatal = true;
    throw err;
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    const err = new Error(`Discord API HTTP ${res.status} on ${path}: ${errText.slice(0, 160)}`);
    err.status = res.status;
    throw err;
  }
  return await res.json();
}

export async function deliverDiscordMessageToTelegram(env, record) {
  const attachments = Array.isArray(record.attachments)
    ? record.attachments
    : (() => {
        try {
          return JSON.parse(record.attachments_json || '[]');
        } catch {
          return [];
        }
      })();
  const embeds = Array.isArray(record.embeds)
    ? record.embeds
    : (() => {
        try {
          return JSON.parse(record.embeds_json || '[]');
        } catch {
          return [];
        }
      })();

  const downloadedAttachments = [];
  const attachmentNotes = [];

  for (const att of attachments) {
    const filename = String(att?.filename || 'attachment').trim();
    const url = String(att?.url || '').trim();
    const declaredSize = Number(att?.size || 0);
    if (!url || !/^https?:\/\//i.test(url)) {
      attachmentNotes.push(`Attachment unavailable: ${filename}`);
      continue;
    }
    if (declaredSize > MAX_WORKER_ATTACHMENT_BYTES) {
      const mb = (declaredSize / (1024 * 1024)).toFixed(1);
      attachmentNotes.push(`Attachment too large for Worker (${filename}, ${mb} MB): ${url}`);
      continue;
    }
    try {
      const attRes = await fetchWithRetry(url, { method: 'GET' }, { attempts: 2, baseDelayMs: 400 });
      if (!attRes.ok) {
        attachmentNotes.push(`Attachment unavailable (${attRes.status}): ${filename}`);
        continue;
      }
      const lenHeader = Number(attRes.headers.get('content-length') || 0);
      if (lenHeader > MAX_WORKER_ATTACHMENT_BYTES) {
        attachmentNotes.push(`Attachment too large for Worker (${filename}): ${url}`);
        continue;
      }
      const buf = new Uint8Array(await attRes.arrayBuffer());
      if (buf.byteLength > MAX_WORKER_ATTACHMENT_BYTES) {
        attachmentNotes.push(`Attachment too large for Worker (${filename}): ${url}`);
        continue;
      }
      downloadedAttachments.push({
        filename,
        contentType: String(att?.content_type || attRes.headers.get('content-type') || 'application/octet-stream'),
        bytes: buf,
        asPhoto: isImageAttachment(att) && buf.byteLength <= TELEGRAM_PHOTO_MAX_BYTES
      });
    } catch {
      attachmentNotes.push(`Attachment download failed: ${filename}`);
    }
  }

  const fullText = formatDiscordMessageHtml({
    channelName: record.channel_name || record.channelName || '',
    channelId: record.channel_id || record.channelId || '',
    authorName: record.author_name || record.authorName || '',
    content: record.content || '',
    embeds,
    attachmentNotes
  });

  if (!fullText && downloadedAttachments.length === 0) {
    return { telegramMessageIds: [], skippedEmpty: true };
  }

  const sentIds = [];
  if (downloadedAttachments.length === 0) {
    const sent = await sendTelegramText(env, {
      text: fullText.slice(0, TELEGRAM_MESSAGE_LIMIT),
      disableWebPagePreview: false
    });
    if (sent.messageId) sentIds.push(sent.messageId);
    return { telegramMessageIds: sentIds };
  }

  // Send text separately first if it exceeds Telegram's 1024-char media caption limit
  let firstCaption = fullText;
  let anchorReplyId = null;
  if (fullText.length > TELEGRAM_CAPTION_LIMIT) {
    const sentTxt = await sendTelegramText(env, {
      text: fullText.slice(0, TELEGRAM_MESSAGE_LIMIT),
      disableWebPagePreview: false
    });
    if (sentTxt.messageId) {
      sentIds.push(sentTxt.messageId);
      anchorReplyId = sentTxt.messageId;
    }
    const chLabel = record.channel_name ? `#${record.channel_name}` : `#${record.channel_id}`;
    firstCaption = `<b>${escapeHtml(chLabel)}</b>` + (record.author_name ? ` · <i>${escapeHtml(record.author_name)}</i>` : '');
  }

  for (let i = 0; i < downloadedAttachments.length; i += 1) {
    const att = downloadedAttachments[i];
    const cap = i === 0 ? firstCaption : `<b>${escapeHtml(att.filename)}</b>`;
    const sent = att.asPhoto
      ? await sendTelegramPhoto(env, {
          filename: att.filename,
          contentBytes: att.bytes,
          caption: cap,
          mimeType: att.contentType,
          replyToMessageId: i === 0 ? anchorReplyId : sentIds[0] || null
        })
      : await sendTelegramDocument(env, {
          filename: att.filename,
          contentBytes: att.bytes,
          caption: cap,
          mimeType: att.contentType,
          replyToMessageId: i === 0 ? anchorReplyId : sentIds[0] || null
        });
    if (sent.messageId) sentIds.push(sent.messageId);
  }

  return { telegramMessageIds: sentIds };
}

export async function runDiscordForwarderCycle(env, db, { dryRun = false } = {}) {
  const guildId = String(env?.DISCORD_GUILD_ID || DEFAULT_DISCORD_GUILD_ID).trim();
  const channelsCfg = parseDiscordChannelsConfig(env);
  const enabledFlag = String(env?.DISCORD_ENABLED ?? 'true').toLowerCase().trim() !== 'false';
  const botToken = String(env?.DISCORD_BOT_TOKEN || '').trim();
  const hasTg = Boolean(String(env?.TELEGRAM_BOT_TOKEN || '').trim() && String(env?.TELEGRAM_CHAT_ID || '').trim());

  if (!enabledFlag) {
    return { enabled: false, reason: 'disabled_by_config', guildId, configuredChannels: channelsCfg };
  }
  if (!botToken) {
    return { enabled: false, reason: 'missing_discord_bot_token', guildId, configuredChannels: channelsCfg };
  }
  if (!hasTg && !dryRun) {
    return { enabled: false, reason: 'missing_telegram_credentials', guildId, configuredChannels: channelsCfg };
  }
  if (!db) {
    return { enabled: false, reason: 'missing_watcher_db_binding', guildId, configuredChannels: channelsCfg };
  }

  const nowIso = new Date().toISOString();
  const summary = {
    enabled: true,
    guildId,
    dryRun,
    initialized: [],
    forwarded: 0,
    retried: 0,
    failed: 0,
    channels: []
  };

  // 1. Retry any previously persisted pending Discord messages independently of live polling
  if (!dryRun) {
    const dueRetries = await listPendingDiscordRetries(db, nowIso, 10);
    for (const row of dueRetries) {
      try {
        const res = await deliverDiscordMessageToTelegram(env, row);
        await updateDiscordMessageState(db, row.message_id, {
          status: 'forwarded',
          telegram_message_ids_json: JSON.stringify(res.telegramMessageIds || []),
          last_error: '',
          next_retry_at: ''
        });
        summary.retried += 1;
        summary.forwarded += 1;
      } catch (err) {
        const nextRetry = Number(row.retry_count || 0) + 1;
        const maxed = nextRetry >= MAX_DISCORD_RETRIES;
        await updateDiscordMessageState(db, row.message_id, {
          status: maxed ? 'failed' : 'pending_retry',
          retry_count: nextRetry,
          next_retry_at: maxed ? '' : computeNextRetryIso(nextRetry),
          last_error: String(err?.message || err).slice(0, 500)
        });
        summary.failed += 1;
      }
    }
  }

  // 2. Poll each configured Discord channel independently
  for (const cfg of channelsCfg) {
    if (!cfg.enabled) {
      summary.channels.push({ id: cfg.id, enabled: false, skipped: true });
      continue;
    }

    let state = await getDiscordChannel(db, cfg.id);
    let channelName = cfg.label || state?.channel_name || '';

    try {
      if (!channelName) {
        try {
          const chMeta = await discordApiGet(`/channels/${cfg.id}`, botToken);
          channelName = String(chMeta?.name || cfg.id);
        } catch (metaErr) {
          if (metaErr?.fatal) throw metaErr;
          channelName = cfg.id;
        }
      }

      // First run baseline: record latest message ID WITHOUT forwarding historical messages
      if (!state?.initialized_at) {
        const latest = await discordApiGet(`/channels/${cfg.id}/messages?limit=1`, botToken);
        const baselineId = Array.isArray(latest) && latest[0]?.id ? String(latest[0].id) : '0';
        if (!dryRun) {
          await upsertDiscordChannel(db, {
            channelId: cfg.id,
            guildId,
            channelName,
            enabled: true,
            lastMessageId: baselineId,
            initializedAt: nowIso,
            lastPolledAt: nowIso,
            lastError: ''
          });
        }
        summary.initialized.push({ id: cfg.id, name: channelName, baselineMessageId: baselineId });
        summary.channels.push({ id: cfg.id, name: channelName, enabled: true, initialized: true, baselineMessageId: baselineId });
        continue;
      }

      const afterParam = state.last_message_id && state.last_message_id !== '0'
        ? `&after=${encodeURIComponent(state.last_message_id)}`
        : '';
      const rawMessages = await discordApiGet(`/channels/${cfg.id}/messages?limit=50${afterParam}`, botToken);
      const msgs = (Array.isArray(rawMessages) ? rawMessages : [])
        .filter((m) => m && m.id)
        .sort((a, b) => compareSnowflakes(a.id, b.id));

      let newestId = state.last_message_id || '0';
      let chForwarded = 0;

      for (const m of msgs) {
        if (state.last_message_id && state.last_message_id !== '0' && compareSnowflakes(m.id, state.last_message_id) <= 0) {
          continue;
        }
        if (compareSnowflakes(m.id, newestId) > 0) {
          newestId = String(m.id);
        }

        const msgRecord = {
          messageId: String(m.id),
          channelId: cfg.id,
          channelName,
          authorName: getDiscordAuthorName(m),
          content: String(m.content || ''),
          attachments: Array.isArray(m.attachments) ? m.attachments : [],
          embeds: Array.isArray(m.embeds) ? m.embeds : [],
          messageCreatedAt: String(m.timestamp || '')
        };

        if (dryRun) {
          chForwarded += 1;
          continue;
        }

        const inserted = await insertDiscordMessageIfAbsent(db, msgRecord);
        if (!inserted) {
          continue;
        }

        try {
          const delivered = await deliverDiscordMessageToTelegram(env, {
            ...msgRecord,
            channel_id: msgRecord.channelId,
            channel_name: msgRecord.channelName,
            author_name: msgRecord.authorName
          });
          await updateDiscordMessageState(db, msgRecord.messageId, {
            status: 'forwarded',
            telegram_message_ids_json: JSON.stringify(delivered.telegramMessageIds || []),
            last_error: '',
            next_retry_at: ''
          });
          chForwarded += 1;
          summary.forwarded += 1;
        } catch (err) {
          await updateDiscordMessageState(db, msgRecord.messageId, {
            status: 'pending_retry',
            retry_count: 1,
            next_retry_at: computeNextRetryIso(1),
            last_error: String(err?.message || err).slice(0, 500)
          });
          summary.failed += 1;
        }
      }

      if (!dryRun) {
        await upsertDiscordChannel(db, {
          channelId: cfg.id,
          guildId,
          channelName,
          enabled: true,
          lastMessageId: newestId,
          initializedAt: state.initialized_at,
          lastPolledAt: nowIso,
          lastError: ''
        });
      }
      summary.channels.push({ id: cfg.id, name: channelName, enabled: true, newMessages: msgs.length, forwarded: chForwarded });
    } catch (err) {
      const errMsg = String(err?.message || err).slice(0, 300);
      console.error(JSON.stringify({ event: 'discord_channel_error', channelId: cfg.id, error: errMsg }));
      if (!dryRun) {
        await upsertDiscordChannel(db, {
          channelId: cfg.id,
          guildId,
          channelName,
          enabled: true,
          lastMessageId: state?.last_message_id || '',
          initializedAt: state?.initialized_at || '',
          lastPolledAt: nowIso,
          lastError: errMsg
        });
      }
      summary.channels.push({ id: cfg.id, name: channelName, enabled: true, error: errMsg });
    }
  }

  return summary;
}

export async function getDiscordStatusSummary(env, db) {
  const guildId = String(env?.DISCORD_GUILD_ID || DEFAULT_DISCORD_GUILD_ID).trim();
  const configuredChannels = parseDiscordChannelsConfig(env);
  const enabledFlag = String(env?.DISCORD_ENABLED ?? 'true').toLowerCase().trim() !== 'false';
  const hasBotToken = Boolean(String(env?.DISCORD_BOT_TOKEN || '').trim());
  const dbStats = db ? await getDiscordStats(db).catch((e) => ({ storageBound: true, error: String(e?.message || e) })) : { storageBound: false };

  return {
    enabled: enabledFlag && hasBotToken,
    reason: !enabledFlag
      ? 'disabled_by_config'
      : !hasBotToken
        ? 'missing_discord_bot_token'
        : 'ready',
    guildId,
    configuredChannels,
    ...dbStats
  };
}
