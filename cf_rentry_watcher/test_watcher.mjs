import assert from 'node:assert/strict';
import test from 'node:test';

import worker, { parseRentryArticleHtml } from './index.js';
import {
  buildChapterFilename,
  buildChapterTxtContent,
  buildTelegraphNodes,
  buildTelegraphTitle,
  buildTelegramChapterCaption,
  publishChapterToTelegramAndTelegraph
} from './publisher.js';
import {
  DEFAULT_DISCORD_CHANNELS,
  DEFAULT_DISCORD_GUILD_ID,
  discordMarkdownToTelegramHtml,
  formatDiscordMessageHtml,
  runDiscordForwarderCycle
} from './discord_forwarder.js';

/** Minimal in-memory D1 mock supporting all SQL statements used by db.js */
function createMockD1() {
  const chapters = new Map();
  const discordChannels = new Map();
  const discordMessages = new Map();
  const meta = new Map();

  function makeStmt(sql, params = []) {
    const q = sql.replace(/\s+/g, ' ').trim();
    const stmt = {
      sql: q,
      params,
      bind(...args) {
        return makeStmt(sql, args);
      },
      async run() {
        if (/^CREATE (TABLE|INDEX)/i.test(q)) return { success: true, meta: { changes: 0 } };
        if (q.startsWith('INSERT INTO watcher_meta')) {
          meta.set(params[0], { key: params[0], value: params[1], updated_at: params[2] });
          return { success: true, meta: { changes: 1 } };
        }
        if (q.startsWith('INSERT INTO published_chapters')) {
          const [ch, title, sourceUrl, wordCount, txtFilename, now] = params;
          const prev = chapters.get(ch);
          if (!prev) {
            chapters.set(ch, {
              chapter_number: ch,
              title,
              source_url: sourceUrl,
              word_count: wordCount,
              txt_filename: txtFilename,
              txt_status: 'pending',
              telegram_message_id: null,
              telegraph_url: '',
              telegraph_path: '',
              telegraph_status: 'pending',
              caption_synced: 0,
              retry_count: 0,
              next_retry_at: '',
              last_error: '',
              created_at: now,
              updated_at: now
            });
          } else {
            if (title) prev.title = title;
            if (sourceUrl) prev.source_url = sourceUrl;
            if (wordCount > 0) prev.word_count = wordCount;
            if (txtFilename) prev.txt_filename = txtFilename;
            prev.updated_at = now;
          }
          return { success: true, meta: { changes: 1 } };
        }
        if (q.startsWith('UPDATE published_chapters SET ')) {
          const ch = params[params.length - 1];
          const row = chapters.get(ch);
          if (!row) return { success: true, meta: { changes: 0 } };
          const setPart = q.slice('UPDATE published_chapters SET '.length, q.indexOf(' WHERE '));
          const assigns = setPart.split(',').map((s) => s.trim());
          for (const a of assigns) {
            const m = /^(\w+)\s*=\s*\?(\d+)$/.exec(a);
            if (m) row[m[1]] = params[Number(m[2]) - 1];
          }
          return { success: true, meta: { changes: 1 } };
        }
        if (q.startsWith('INSERT INTO discord_channels')) {
          const [channelId, guildId, channelName, enabled, lastMessageId, initializedAt, lastPolledAt, lastError] = params;
          const prev = discordChannels.get(channelId);
          if (!prev) {
            discordChannels.set(channelId, {
              channel_id: channelId,
              guild_id: guildId,
              channel_name: channelName,
              enabled,
              last_message_id: lastMessageId,
              initialized_at: initializedAt,
              last_polled_at: lastPolledAt,
              last_error: lastError
            });
          } else {
            prev.guild_id = guildId;
            if (channelName) prev.channel_name = channelName;
            prev.enabled = enabled;
            if (lastMessageId) prev.last_message_id = lastMessageId;
            if (initializedAt) prev.initialized_at = initializedAt;
            if (lastPolledAt) prev.last_polled_at = lastPolledAt;
            prev.last_error = lastError;
          }
          return { success: true, meta: { changes: 1 } };
        }
        if (q.startsWith('INSERT OR IGNORE INTO discord_messages')) {
          const [messageId, channelId, channelName, authorName, content, attachmentsJson, embedsJson, messageCreatedAt, now] = params;
          if (discordMessages.has(messageId)) {
            return { success: true, meta: { changes: 0 } };
          }
          discordMessages.set(messageId, {
            message_id: messageId,
            channel_id: channelId,
            channel_name: channelName,
            author_name: authorName,
            content,
            attachments_json: attachmentsJson,
            embeds_json: embedsJson,
            status: 'pending',
            telegram_message_ids_json: '[]',
            retry_count: 0,
            next_retry_at: '',
            last_error: '',
            message_created_at: messageCreatedAt,
            created_at: now,
            updated_at: now
          });
          return { success: true, meta: { changes: 1 } };
        }
        if (q.startsWith('UPDATE discord_messages SET ')) {
          const msgId = params[params.length - 1];
          const row = discordMessages.get(msgId);
          if (!row) return { success: true, meta: { changes: 0 } };
          const setPart = q.slice('UPDATE discord_messages SET '.length, q.indexOf(' WHERE '));
          const assigns = setPart.split(',').map((s) => s.trim());
          for (const a of assigns) {
            const m = /^(\w+)\s*=\s*\?(\d+)$/.exec(a);
            if (m) row[m[1]] = params[Number(m[2]) - 1];
          }
          return { success: true, meta: { changes: 1 } };
        }
        throw new Error('Unhandled SQL run: ' + q);
      },
      async first() {
        if (q.includes('FROM watcher_meta WHERE key =')) return meta.get(params[0]) || null;
        if (q.includes('FROM published_chapters WHERE chapter_number =')) return chapters.get(params[0]) || null;
        if (q.includes('FROM discord_channels WHERE channel_id =')) return discordChannels.get(params[0]) || null;
        if (q.includes('FROM published_chapters') && q.includes('COUNT(*)')) {
          const arr = Array.from(chapters.values());
          return {
            total: arr.length,
            txt_uploaded: arr.filter((r) => r.txt_status === 'uploaded').length,
            telegraph_published: arr.filter((r) => r.telegraph_status === 'published').length,
            pending_retries: arr.filter((r) => r.txt_status === 'pending_retry' || r.telegraph_status === 'pending_retry' || (r.txt_status === 'uploaded' && r.telegraph_status === 'published' && r.caption_synced === 0)).length,
            failed: arr.filter((r) => r.txt_status === 'failed' || r.telegraph_status === 'failed').length
          };
        }
        if (q.includes('FROM discord_messages') && q.includes('COUNT(*)')) {
          const arr = Array.from(discordMessages.values());
          return {
            total: arr.length,
            forwarded: arr.filter((r) => r.status === 'forwarded').length,
            pending_retries: arr.filter((r) => r.status === 'pending' || r.status === 'pending_retry').length,
            failed: arr.filter((r) => r.status === 'failed').length
          };
        }
        return null;
      },
      async all() {
        if (q.includes('FROM published_chapters') && q.includes('ORDER BY chapter_number DESC')) {
          return { results: Array.from(chapters.values()).sort((a, b) => b.chapter_number - a.chapter_number).slice(0, 5) };
        }
        if (q.includes('FROM published_chapters') && q.includes('next_retry_at')) {
          const nowIso = params[0];
          return {
            results: Array.from(chapters.values()).filter(
              (r) =>
                (r.txt_status === 'pending' ||
                  r.txt_status === 'pending_retry' ||
                  r.telegraph_status === 'pending' ||
                  r.telegraph_status === 'pending_retry' ||
                  (r.txt_status === 'uploaded' && r.telegraph_status === 'published' && r.caption_synced === 0)) &&
                (!r.next_retry_at || r.next_retry_at <= nowIso)
            )
          };
        }
        if (q.includes('FROM discord_channels ORDER BY')) {
          return { results: Array.from(discordChannels.values()).sort((a, b) => a.channel_id.localeCompare(b.channel_id)) };
        }
        if (q.includes('FROM discord_messages') && q.includes('next_retry_at')) {
          const nowIso = params[0];
          return {
            results: Array.from(discordMessages.values()).filter(
              (r) => (r.status === 'pending' || r.status === 'pending_retry') && (!r.next_retry_at || r.next_retry_at <= nowIso)
            )
          };
        }
        return { results: [] };
      }
    };
    return stmt;
  }

  return {
    chapters,
    discordChannels,
    discordMessages,
    prepare(sql) {
      return makeStmt(sql);
    },
    async batch(stmts) {
      const out = [];
      for (const s of stmts) out.push(await s.run());
      return out;
    }
  };
}

const SAMPLE_PARAS = Array.from(
  { length: 12 },
  (_, i) => `Paragraph ${i + 1}: Sunny marched alongside the obsidian legion through the shattered ruins of the ancient citadel.`
);

const SAMPLE_RENTRY_HTML = `
<html>
  <head><title>3281 Marching Legions</title></head>
  <body>
    <article>
      <script>alert("ignore")</script>
      <h1>3281 Marching Legions<a class="headerlink" href="#top">¶</a></h1>
      <p><a href="https://rentry.co/3280ss">3280 Life and Death</a></p>
      <p>3281 Marching Legions</p>
      ${SAMPLE_PARAS.map((p) => `<p>${p}</p>`).join('\n')}
      <p><a href="https://rentry.co/3282ss">3282ss</a></p>
      <div class="warning-box"><p>Ignore warning box</p></div>
    </article>
  </body>
</html>`;

test('Rentry parser extracts full story paragraphs cleanly without nav/warnings/duplicates', () => {
  const parsed = parseRentryArticleHtml(SAMPLE_RENTRY_HTML, 3281);
  assert.equal(parsed.chapter, 3281);
  assert.equal(parsed.title, 'Marching Legions');
  assert.equal(parsed.published, true);
  assert.equal(parsed.paragraphCount, 12);
  assert.equal(parsed.nextSlug, '3282ss');
  assert.ok(parsed.formattedText.startsWith('Chapter 3281: Marching Legions\n\nParagraph 1:'));
  assert.ok(!parsed.formattedText.includes('3280 Life and Death'));
  assert.ok(!parsed.formattedText.includes('Ignore warning box'));
  assert.equal(buildChapterFilename(3281, 'Marching: Legions?'), '3281 - Marching Legions.txt');
  assert.equal(buildTelegraphTitle(3281, 'Marching Legions'), '3281 Marching Legions');
  assert.ok(buildChapterTxtContent(3281, 'Marching Legions', ['A', 'B']).includes('A\n\nB'));
  const cap = buildTelegramChapterCaption({
    chapterNumber: 3281,
    title: 'Marching Legions',
    filename: '3281 - Marching Legions.txt',
    telegraphUrl: 'https://telegra.ph/3281-Marching-Legions-12-24'
  });
  assert.ok(cap.includes('Chapter 3281: Marching Legions'));
  assert.ok(cap.includes('https://telegra.ph/3281-Marching-Legions-12-24'));
  assert.ok(cap.includes('"3281 - Marching Legions.txt"'));
});

test('Telegraph node builder enforces safe 64KB byte cap', () => {
  const huge = Array.from({ length: 40 }, () => 'word '.repeat(500));
  const built = buildTelegraphNodes(huge, 10_000);
  assert.equal(built.truncated, true);
  assert.ok(JSON.stringify(built.nodes).length < 11_000);
});

test('Chapter publishing uploads TXT + Telegraph once, prevents duplicates, and recovers from partial failure', async () => {
  const db = createMockD1();
  const parsed = {
    chapter: 3281,
    title: 'Marching Legions',
    published: true,
    url: 'https://rentry.org/3281ss',
    paragraphs: SAMPLE_PARAS,
    wordCount: 180
  };
  const env = {
    TELEGRAM_BOT_TOKEN: 'tg_tok',
    TELEGRAM_CHAT_ID: '-1005805178570',
    TELEGRAM_CHANNEL_USERNAME: '@NS_Shadow_Slave',
    TELEGRAPH_ACCESS_TOKEN: 'tph_tok',
    TELEGRAPH_API_BASE: 'https://api.telegra.ph'
  };

  let telegraphCalls = 0;
  let tgDocCalls = 0;
  let tgEditCalls = 0;
  let failTelegraphOnce = true;

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u.includes('/createPage')) {
      telegraphCalls += 1;
      const body = JSON.parse(init.body);
      assert.equal(body.title, '3281 Marching Legions');
      if (failTelegraphOnce) {
        failTelegraphOnce = false;
        return new Response(JSON.stringify({ ok: false, error: 'TEMP_FAIL' }), { status: 400 });
      }
      return new Response(
        JSON.stringify({
          ok: true,
          result: { path: '3281-Marching-Legions-12-24', url: 'https://telegra.ph/3281-Marching-Legions-12-24' }
        }),
        { status: 200 }
      );
    }
    if (u.includes('/sendDocument')) {
      tgDocCalls += 1;
      const fd = init.body;
      const doc = fd.get('document');
      assert.equal(doc.name, '3281 - Marching Legions.txt');
      return new Response(JSON.stringify({ ok: true, result: { message_id: 501 } }), { status: 200 });
    }
    if (u.includes('/editMessageCaption')) {
      tgEditCalls += 1;
      const body = JSON.parse(init.body);
      assert.equal(body.message_id, 501);
      assert.ok(body.caption.includes('https://telegra.ph/3281-Marching-Legions-12-24'));
      return new Response(JSON.stringify({ ok: true, result: {} }), { status: 200 });
    }
    throw new Error('Unexpected fetch: ' + u);
  };

  try {
    // 1. First attempt: Telegraph fails temporarily, TXT still delivered safely!
    const r1 = await publishChapterToTelegramAndTelegraph(env, db, parsed);
    assert.equal(r1.ok, false);
    assert.equal(r1.txtStatus, 'uploaded');
    assert.equal(r1.telegraphStatus, 'pending_retry');
    assert.equal(tgDocCalls, 1);

    // 2. Retry succeeds on Telegraph and edits the existing Telegram caption (no duplicate TXT!)
    const r2 = await publishChapterToTelegramAndTelegraph(env, db, parsed);
    assert.equal(r2.ok, true);
    assert.equal(r2.telegraphUrl, 'https://telegra.ph/3281-Marching-Legions-12-24');
    assert.equal(tgDocCalls, 1);
    assert.equal(tgEditCalls, 1);

    // 3. Re-running again is a complete no-op duplicate guard
    const r3 = await publishChapterToTelegramAndTelegraph(env, db, parsed);
    assert.equal(r3.ok, true);
    assert.equal(r3.skipped, true);
    assert.equal(r3.reason, 'already_published');
    assert.equal(telegraphCalls, 2);
    assert.equal(tgDocCalls, 1);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Discord forwarder skips history, handles 3 channels, markdown, images, docs, dedup, and retries', async () => {
  const db = createMockD1();
  assert.equal(DEFAULT_DISCORD_GUILD_ID, '982182985862377522');
  assert.equal(DEFAULT_DISCORD_CHANNELS.length, 3);

  const md = discordMarkdownToTelegramHtml('**Bold** *ital* `code` [docs](https://example.com) <script>');
  assert.ok(md.includes('<b>Bold</b>'));
  assert.ok(md.includes('<i>ital</i>'));
  assert.ok(md.includes('<code>code</code>'));
  assert.ok(md.includes('<a href="https://example.com">docs</a>'));
  assert.ok(md.includes('&lt;script&gt;'));

  const htmlMsg = formatDiscordMessageHtml({
    channelName: 'announcements',
    authorName: 'Guilty',
    content: 'New link https://novelstream.site'
  });
  assert.ok(htmlMsg.includes('#announcements'));
  assert.ok(htmlMsg.includes('Guilty'));
  assert.ok(htmlMsg.includes('https://novelstream.site'));

  const env = {
    DISCORD_ENABLED: 'true',
    DISCORD_BOT_TOKEN: 'disc_tok',
    TELEGRAM_BOT_TOKEN: 'tg_tok',
    TELEGRAM_CHAT_ID: '-1005805178570',
    DISCORD_CHANNELS: JSON.stringify([
      { id: '982237628168540210', enabled: true },
      { id: '982238059359797278', enabled: true },
      { id: '1541500699492487238', enabled: false } // verify per-channel toggle
    ])
  };

  let pollStage = 1;
  let failFirstTgSend = true;
  const tgEvents = [];

  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url, init = {}) => {
    const u = String(url);
    if (u.endsWith('/channels/982237628168540210')) {
      return new Response(JSON.stringify({ id: '982237628168540210', name: 'updates' }), { status: 200 });
    }
    if (u.endsWith('/channels/982238059359797278')) {
      return new Response(JSON.stringify({ id: '982238059359797278', name: 'media' }), { status: 200 });
    }
    if (u.includes('/channels/982237628168540210/messages')) {
      if (pollStage === 1) {
        return new Response(JSON.stringify([{ id: '100', content: 'old historical message' }]), { status: 200 });
      }
      return new Response(
        JSON.stringify([
          {
            id: '101',
            author: { global_name: 'ModA', username: 'moda' },
            content: 'Check https://example.com',
            attachments: [],
            embeds: [],
            timestamp: '2026-12-24T17:00:00Z'
          }
        ]),
        { status: 200 }
      );
    }
    if (u.includes('/channels/982238059359797278/messages')) {
      if (pollStage === 1) {
        return new Response(JSON.stringify([{ id: '200', content: 'old media' }]), { status: 200 });
      }
      return new Response(
        JSON.stringify([
          {
            id: '201',
            author: { username: 'Artist' },
            content: 'New art and notes',
            attachments: [
              { filename: 'cover.png', url: 'https://cdn.example/cover.png', content_type: 'image/png', size: 12 },
              { filename: 'notes.txt', url: 'https://cdn.example/notes.txt', content_type: 'text/plain', size: 10 }
            ],
            embeds: [],
            timestamp: '2026-12-24T17:01:00Z'
          }
        ]),
        { status: 200 }
      );
    }
    if (u === 'https://cdn.example/cover.png') {
      return new Response(new Uint8Array([137, 80, 78, 71]), { status: 200, headers: { 'content-type': 'image/png' } });
    }
    if (u === 'https://cdn.example/notes.txt') {
      return new Response('hello note', { status: 200, headers: { 'content-type': 'text/plain' } });
    }
    if (u.includes('/sendMessage')) {
      if (failFirstTgSend) {
        failFirstTgSend = false;
        return new Response(JSON.stringify({ ok: false, description: 'Temp error' }), { status: 400 });
      }
      tgEvents.push({ type: 'text', body: JSON.parse(init.body) });
      return new Response(JSON.stringify({ ok: true, result: { message_id: 901 } }), { status: 200 });
    }
    if (u.includes('/sendPhoto')) {
      tgEvents.push({ type: 'photo', filename: init.body.get('photo').name });
      return new Response(JSON.stringify({ ok: true, result: { message_id: 902 } }), { status: 200 });
    }
    if (u.includes('/sendDocument')) {
      tgEvents.push({ type: 'doc', filename: init.body.get('document').name });
      return new Response(JSON.stringify({ ok: true, result: { message_id: 903 } }), { status: 200 });
    }
    throw new Error('Unexpected fetch: ' + u);
  };

  try {
    // Pass 1: initializes cursors WITHOUT forwarding history
    const initRes = await runDiscordForwarderCycle(env, db);
    assert.equal(initRes.forwarded, 0);
    assert.equal(initRes.initialized.length, 2);
    assert.equal(tgEvents.length, 0);
    assert.equal(initRes.channels.find((c) => c.id === '1541500699492487238').skipped, true);

    // Pass 2: forwards image + doc on channel 2, fails msg 101 temporarily (queued for retry)
    pollStage = 2;
    const pass2 = await runDiscordForwarderCycle(env, db);
    assert.equal(pass2.forwarded, 1);
    assert.equal(pass2.failed, 1);
    assert.ok(tgEvents.some((e) => e.type === 'photo' && e.filename === 'cover.png'));
    assert.ok(tgEvents.some((e) => e.type === 'doc' && e.filename === 'notes.txt'));

    // Force retry window due & re-run: retries msg 101 cleanly and does NOT duplicate msg 201!
    db.discordMessages.get('101').next_retry_at = '2000-01-01T00:00:00.000Z';
    const pass3 = await runDiscordForwarderCycle(env, db);
    assert.equal(pass3.retried, 1);
    assert.equal(pass3.forwarded, 1);
    assert.equal(tgEvents.filter((e) => e.type === 'text').length, 1);
    assert.equal(tgEvents.filter((e) => e.type === 'photo').length, 1);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Regression: GET /status remains backwards-compatible and scheduled() isolates failures', async () => {
  const db = createMockD1();
  const dbJson = JSON.stringify([
    { role: 'chapter_audio', original_name: 'Shadow Slave - Chapter 3281 - Marching Legions.opus', chapters: [3281] }
  ]);
  let dispatched = false;
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    const u = String(url);
    if (u.includes('db.json')) return new Response(dbJson, { status: 200 });
    if (u.includes('rentry.org/3282ss')) return new Response(SAMPLE_RENTRY_HTML.replaceAll('3281', '3282').replaceAll('3282ss', '3283ss'), { status: 200 });
    if (u.includes('/actions/workflows/') && u.includes('/runs')) return new Response(JSON.stringify({ workflow_runs: [] }), { status: 200 });
    if (u.includes('/dispatches')) {
      dispatched = true;
      return new Response(null, { status: 204 });
    }
    if (u.includes('/sendDocument') || u.includes('/createPage')) {
      return new Response('boom', { status: 500 });
    }
    throw new Error('Unexpected fetch: ' + u);
  };

  try {
    const env = {
      GH_PAT: 'gh_ok',
      WATCHER_DB: db,
      TELEGRAM_BOT_TOKEN: 'tg_tok',
      TELEGRAM_CHAT_ID: '-1005805178570',
      TELEGRAPH_ACCESS_TOKEN: 'tph_tok'
    };

    const stRes = await worker.fetch(new Request('https://watcher.test/status'), env);
    const st = await stRes.json();
    assert.equal(st.hfMaxChapter, 3281);
    assert.equal(st.nextChapter, 3282);
    assert.equal(st.published, true);
    assert.equal(st.dispatched, false);
    assert.equal(st.reason, 'read_only_status');
    assert.equal(st.ghAuth.ok, true);
    assert.equal(st.publishing.storageBound, true);
    assert.equal(st.discord.enabled, false);
    assert.equal(st.discord.reason, 'missing_discord_bot_token');
    assert.equal(dispatched, false);

    // Scheduled still dispatches GH workflow even if Telegram/Telegraph return 500!
    await worker.scheduled({}, env, null);
    assert.equal(dispatched, true);

    // Auth check fails cleanly on /admin/publish-chapter
    const unauth = await worker.fetch(new Request('https://watcher.test/admin/publish-chapter?chapter=3281', { method: 'POST' }), env);
    assert.equal(unauth.status, 401);
  } finally {
    globalThis.fetch = origFetch;
  }
});
