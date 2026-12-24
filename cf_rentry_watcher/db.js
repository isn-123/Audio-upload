/**
 * D1 persistence layer for shadow-slave-rentry-watcher.
 * Provides strongly-consistent duplicate prevention and retry tracking across
 * chapter TXT uploads, Telegraph publications, Discord forwarding cursors, and
 * watcher status snapshots.
 */

const INITIALIZED_DBS = new WeakSet();

const SCHEMA_STATEMENTS = [
  `CREATE TABLE IF NOT EXISTS published_chapters (
    chapter_number INTEGER PRIMARY KEY,
    title TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    word_count INTEGER NOT NULL DEFAULT 0,
    txt_filename TEXT NOT NULL DEFAULT '',
    txt_status TEXT NOT NULL DEFAULT 'pending',
    telegram_message_id INTEGER,
    telegraph_url TEXT NOT NULL DEFAULT '',
    telegraph_path TEXT NOT NULL DEFAULT '',
    telegraph_status TEXT NOT NULL DEFAULT 'pending',
    caption_synced INTEGER NOT NULL DEFAULT 0,
    retry_count INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  )`,
  `CREATE TABLE IF NOT EXISTS discord_channels (
    channel_id TEXT PRIMARY KEY,
    guild_id TEXT NOT NULL,
    channel_name TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1,
    last_message_id TEXT NOT NULL DEFAULT '',
    initialized_at TEXT NOT NULL DEFAULT '',
    last_polled_at TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT ''
  )`,
  `CREATE TABLE IF NOT EXISTS discord_messages (
    message_id TEXT PRIMARY KEY,
    channel_id TEXT NOT NULL,
    channel_name TEXT NOT NULL DEFAULT '',
    author_name TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    attachments_json TEXT NOT NULL DEFAULT '[]',
    embeds_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    telegram_message_ids_json TEXT NOT NULL DEFAULT '[]',
    retry_count INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    message_created_at TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
  )`,
  `CREATE INDEX IF NOT EXISTS idx_discord_messages_status_retry ON discord_messages(status, next_retry_at)`,
  `CREATE INDEX IF NOT EXISTS idx_published_chapters_retry ON published_chapters(txt_status, telegraph_status, caption_synced, next_retry_at)`,
  `CREATE TABLE IF NOT EXISTS watcher_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
  )`
];

export async function ensureWatcherSchema(db) {
  if (!db) return false;
  if (INITIALIZED_DBS.has(db)) return true;
  await db.batch(SCHEMA_STATEMENTS.map((sql) => db.prepare(sql)));
  INITIALIZED_DBS.add(db);
  return true;
}

export async function getWatcherMeta(db, key) {
  if (!db) return null;
  await ensureWatcherSchema(db);
  const row = await db
    .prepare('SELECT value, updated_at FROM watcher_meta WHERE key = ?1')
    .bind(String(key))
    .first();
  if (!row) return null;
  try {
    return JSON.parse(row.value);
  } catch {
    return row.value;
  }
}

export async function setWatcherMeta(db, key, value) {
  if (!db) return;
  await ensureWatcherSchema(db);
  const now = new Date().toISOString();
  await db
    .prepare(
      `INSERT INTO watcher_meta (key, value, updated_at)
       VALUES (?1, ?2, ?3)
       ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at`
    )
    .bind(String(key), JSON.stringify(value), now)
    .run();
}

export async function getPublishedChapter(db, chapterNumber) {
  if (!db) return null;
  await ensureWatcherSchema(db);
  return await db
    .prepare('SELECT * FROM published_chapters WHERE chapter_number = ?1')
    .bind(Number(chapterNumber))
    .first();
}

export async function upsertChapterDraft(db, { chapterNumber, title = '', sourceUrl = '', wordCount = 0, txtFilename = '' }) {
  await ensureWatcherSchema(db);
  const now = new Date().toISOString();
  await db
    .prepare(
      `INSERT INTO published_chapters (
         chapter_number, title, source_url, word_count, txt_filename,
         txt_status, telegraph_status, caption_synced, retry_count,
         next_retry_at, last_error, created_at, updated_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, 'pending', 'pending', 0, 0, '', '', ?6, ?6)
       ON CONFLICT(chapter_number) DO UPDATE SET
         title = CASE WHEN excluded.title != '' THEN excluded.title ELSE published_chapters.title END,
         source_url = CASE WHEN excluded.source_url != '' THEN excluded.source_url ELSE published_chapters.source_url END,
         word_count = CASE WHEN excluded.word_count > 0 THEN excluded.word_count ELSE published_chapters.word_count END,
         txt_filename = CASE WHEN excluded.txt_filename != '' THEN excluded.txt_filename ELSE published_chapters.txt_filename END,
         updated_at = excluded.updated_at`
    )
    .bind(Number(chapterNumber), String(title), String(sourceUrl), Number(wordCount) || 0, String(txtFilename), now)
    .run();
  return await getPublishedChapter(db, chapterNumber);
}

export async function updateChapterPublishState(db, chapterNumber, patch = {}) {
  await ensureWatcherSchema(db);
  const allowed = [
    'title',
    'source_url',
    'word_count',
    'txt_filename',
    'txt_status',
    'telegram_message_id',
    'telegraph_url',
    'telegraph_path',
    'telegraph_status',
    'caption_synced',
    'retry_count',
    'next_retry_at',
    'last_error'
  ];
  const sets = [];
  const params = [];
  let idx = 1;
  for (const key of allowed) {
    if (Object.prototype.hasOwnProperty.call(patch, key)) {
      sets.push(`${key} = ?${idx}`);
      params.push(patch[key]);
      idx += 1;
    }
  }
  sets.push(`updated_at = ?${idx}`);
  params.push(new Date().toISOString());
  idx += 1;
  params.push(Number(chapterNumber));
  await db
    .prepare(`UPDATE published_chapters SET ${sets.join(', ')} WHERE chapter_number = ?${idx}`)
    .bind(...params)
    .run();
  return await getPublishedChapter(db, chapterNumber);
}

export async function listPendingChapterRetries(db, nowIso, limit = 5) {
  if (!db) return [];
  await ensureWatcherSchema(db);
  const res = await db
    .prepare(
      `SELECT * FROM published_chapters
       WHERE (
         txt_status IN ('pending', 'pending_retry')
         OR telegraph_status IN ('pending', 'pending_retry')
         OR (txt_status = 'uploaded' AND telegraph_status = 'published' AND caption_synced = 0)
       )
       AND (next_retry_at = '' OR next_retry_at <= ?1)
       ORDER BY chapter_number ASC
       LIMIT ?2`
    )
    .bind(String(nowIso), Number(limit) || 5)
    .all();
  return Array.isArray(res?.results) ? res.results : [];
}

export async function getPublishingStats(db) {
  if (!db) return { storageBound: false };
  await ensureWatcherSchema(db);
  const [countsRow, latestRes] = await Promise.all([
    db
      .prepare(
        `SELECT
           COUNT(*) AS total,
           SUM(CASE WHEN txt_status = 'uploaded' THEN 1 ELSE 0 END) AS txt_uploaded,
           SUM(CASE WHEN telegraph_status = 'published' THEN 1 ELSE 0 END) AS telegraph_published,
           SUM(CASE WHEN txt_status = 'pending_retry' OR telegraph_status = 'pending_retry' OR (txt_status = 'uploaded' AND telegraph_status = 'published' AND caption_synced = 0) THEN 1 ELSE 0 END) AS pending_retries,
           SUM(CASE WHEN txt_status = 'failed' OR telegraph_status = 'failed' THEN 1 ELSE 0 END) AS failed
         FROM published_chapters`
      )
      .first(),
    db
      .prepare(
        `SELECT chapter_number, title, txt_filename, txt_status, telegraph_url, telegraph_status, caption_synced, telegram_message_id, last_error, updated_at
         FROM published_chapters
         ORDER BY chapter_number DESC
         LIMIT 5`
      )
      .all()
  ]);
  return {
    storageBound: true,
    total: Number(countsRow?.total || 0),
    txtUploaded: Number(countsRow?.txt_uploaded || 0),
    telegraphPublished: Number(countsRow?.telegraph_published || 0),
    pendingRetries: Number(countsRow?.pending_retries || 0),
    failed: Number(countsRow?.failed || 0),
    recent: (latestRes?.results || []).map((r) => ({
      chapter: r.chapter_number,
      title: r.title,
      txtFilename: r.txt_filename,
      txtStatus: r.txt_status,
      telegraphUrl: r.telegraph_url,
      telegraphStatus: r.telegraph_status,
      captionSynced: Boolean(r.caption_synced),
      telegramMessageId: r.telegram_message_id,
      ...(r.last_error ? { lastError: r.last_error } : {}),
      updatedAt: r.updated_at
    }))
  };
}

export async function getDiscordChannel(db, channelId) {
  if (!db) return null;
  await ensureWatcherSchema(db);
  return await db
    .prepare('SELECT * FROM discord_channels WHERE channel_id = ?1')
    .bind(String(channelId))
    .first();
}

export async function upsertDiscordChannel(db, row) {
  await ensureWatcherSchema(db);
  await db
    .prepare(
      `INSERT INTO discord_channels (
         channel_id, guild_id, channel_name, enabled, last_message_id,
         initialized_at, last_polled_at, last_error
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
       ON CONFLICT(channel_id) DO UPDATE SET
         guild_id = excluded.guild_id,
         channel_name = CASE WHEN excluded.channel_name != '' THEN excluded.channel_name ELSE discord_channels.channel_name END,
         enabled = excluded.enabled,
         last_message_id = CASE WHEN excluded.last_message_id != '' THEN excluded.last_message_id ELSE discord_channels.last_message_id END,
         initialized_at = CASE WHEN excluded.initialized_at != '' THEN excluded.initialized_at ELSE discord_channels.initialized_at END,
         last_polled_at = CASE WHEN excluded.last_polled_at != '' THEN excluded.last_polled_at ELSE discord_channels.last_polled_at END,
         last_error = excluded.last_error`
    )
    .bind(
      String(row.channelId),
      String(row.guildId || ''),
      String(row.channelName || ''),
      row.enabled === false ? 0 : 1,
      String(row.lastMessageId || ''),
      String(row.initializedAt || ''),
      String(row.lastPolledAt || ''),
      String(row.lastError || '')
    )
    .run();
  return await getDiscordChannel(db, row.channelId);
}

export async function listDiscordChannelStates(db) {
  if (!db) return [];
  await ensureWatcherSchema(db);
  const res = await db.prepare('SELECT * FROM discord_channels ORDER BY channel_id ASC').all();
  return Array.isArray(res?.results) ? res.results : [];
}

export async function insertDiscordMessageIfAbsent(db, msg) {
  await ensureWatcherSchema(db);
  const now = new Date().toISOString();
  const res = await db
    .prepare(
      `INSERT OR IGNORE INTO discord_messages (
         message_id, channel_id, channel_name, author_name, content,
         attachments_json, embeds_json, status, telegram_message_ids_json,
         retry_count, next_retry_at, last_error, message_created_at, created_at, updated_at
       ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'pending', '[]', 0, '', '', ?8, ?9, ?9)`
    )
    .bind(
      String(msg.messageId),
      String(msg.channelId),
      String(msg.channelName || ''),
      String(msg.authorName || ''),
      String(msg.content || ''),
      JSON.stringify(msg.attachments || []),
      JSON.stringify(msg.embeds || []),
      String(msg.messageCreatedAt || ''),
      now
    )
    .run();
  return Number(res?.meta?.changes || 0) > 0;
}

export async function updateDiscordMessageState(db, messageId, patch = {}) {
  await ensureWatcherSchema(db);
  const allowed = ['status', 'telegram_message_ids_json', 'retry_count', 'next_retry_at', 'last_error'];
  const sets = [];
  const params = [];
  let idx = 1;
  for (const key of allowed) {
    if (Object.prototype.hasOwnProperty.call(patch, key)) {
      sets.push(`${key} = ?${idx}`);
      params.push(patch[key]);
      idx += 1;
    }
  }
  sets.push(`updated_at = ?${idx}`);
  params.push(new Date().toISOString());
  idx += 1;
  params.push(String(messageId));
  await db
    .prepare(`UPDATE discord_messages SET ${sets.join(', ')} WHERE message_id = ?${idx}`)
    .bind(...params)
    .run();
}

export async function listPendingDiscordRetries(db, nowIso, limit = 10) {
  if (!db) return [];
  await ensureWatcherSchema(db);
  const res = await db
    .prepare(
      `SELECT * FROM discord_messages
       WHERE status IN ('pending', 'pending_retry')
       AND (next_retry_at = '' OR next_retry_at <= ?1)
       ORDER BY created_at ASC
       LIMIT ?2`
    )
    .bind(String(nowIso), Number(limit) || 10)
    .all();
  return Array.isArray(res?.results) ? res.results : [];
}

export async function getDiscordStats(db) {
  if (!db) return { storageBound: false };
  await ensureWatcherSchema(db);
  const [countsRow, channels] = await Promise.all([
    db
      .prepare(
        `SELECT
           COUNT(*) AS total,
           SUM(CASE WHEN status = 'forwarded' THEN 1 ELSE 0 END) AS forwarded,
           SUM(CASE WHEN status IN ('pending', 'pending_retry') THEN 1 ELSE 0 END) AS pending_retries,
           SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed
         FROM discord_messages`
      )
      .first(),
    listDiscordChannelStates(db)
  ]);
  return {
    storageBound: true,
    totalTracked: Number(countsRow?.total || 0),
    forwarded: Number(countsRow?.forwarded || 0),
    pendingRetries: Number(countsRow?.pending_retries || 0),
    failed: Number(countsRow?.failed || 0),
    channels: channels.map((c) => ({
      id: c.channel_id,
      guildId: c.guild_id,
      name: c.channel_name || '',
      enabled: Boolean(c.enabled),
      initialized: Boolean(c.initialized_at),
      lastMessageId: c.last_message_id || '',
      lastPolledAt: c.last_polled_at || '',
      ...(c.last_error ? { lastError: c.last_error } : {})
    }))
  };
}
