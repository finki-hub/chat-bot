import { describe, expect, it } from 'vitest';

/* eslint-disable camelcase -- fixtures mirror the Python SSE wire contract. */
import { type ParsedEvent, parseProtocolV2 } from '@/lib/sse';

const DONE: ParsedEvent = { type: 'done' };
const DONE_FRAME = 'event: done\ndata: {}\n\n';
const SAFE_ERROR_MESSAGE = 'Request failed';

const token = (text: string): ParsedEvent => ({ text, type: 'token' });

const source = (chunks: string[]): AsyncIterable<string> => ({
  async *[Symbol.asyncIterator]() {
    for (const chunk of chunks) {
      yield await chunk;
    }
  },
});

const collect = async (...chunks: string[]): Promise<ParsedEvent[]> => {
  const out: ParsedEvent[] = [];
  const stream = parseProtocolV2(source(chunks));

  for await (const ev of stream) {
    out.push(ev);
  }

  return out;
};

describe('parseProtocolV2', () => {
  it('parses a plain token stream ending in done', async () => {
    const events = await collect(
      'event: token\ndata: {"text":"Здраво"}\n\n',
      'event: token\ndata: {"text":", свете"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([token('Здраво'), token(', свете'), DONE]);
  });

  it('parses the tool path: status, reset, then answer tokens', async () => {
    const events = await collect(
      'event: status\ndata: {"state":"tool_call","label":"🔍 Пребарувам…","tool":"search_docs"}\n\n',
      'event: token\ndata: {"text":"некаков преамбула"}\n\n',
      'event: reset\ndata: {}\n\n',
      'event: token\ndata: {"text":"вистински одговор"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      {
        label: '🔍 Пребарувам…',
        state: 'tool_call',
        tool: 'search_docs',
        type: 'status',
      },
      token('некаков преамбула'),
      { type: 'reset' },
      token('вистински одговор'),
      DONE,
    ]);
  });

  it('buffers a frame split across multiple chunks', async () => {
    const events = await collect(
      'event: token\nda',
      'ta: {"text":"спл',
      'ит"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([token('сплит'), DONE]);
  });

  it('maps error frames to typed error events and clamps unknown codes', async () => {
    const events = await collect(
      'event: error\ndata: {"code":"interrupted","message":"provider secret: https://secret.invalid"}\n\n',
      'event: error\ndata: {"code":"credential_required","message":"provider detail: secret"}\n\n',
      'event: error\ndata: {"code":"no_answer","message":"retrieval detail: secret"}\n\n',
      'event: error\ndata: {"code":"weird","message":"provider detail: secret"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      { code: 'interrupted', message: SAFE_ERROR_MESSAGE, type: 'error' },
      {
        code: 'credential_required',
        message: SAFE_ERROR_MESSAGE,
        type: 'error',
      },
      { code: 'no_answer', message: SAFE_ERROR_MESSAGE, type: 'error' },
      { code: 'agent_error', message: SAFE_ERROR_MESSAGE, type: 'error' },
      DONE,
    ]);
  });

  it('preserves reset metadata only for exhausted sponsored quota errors', async () => {
    const events = await collect(
      'event: error\ndata: {"code":"free_quota_exhausted","message":"quota provider secret","resets_at":"2026-07-18T12:00:00Z","endpoint":"https://secret.invalid"}\n\n',
      'event: error\ndata: {"code":"free_tier_unavailable","message":"offline provider detail","resets_at":"2026-07-18T12:00:00Z"}\n\n',
      'event: error\ndata: {"code":"sponsored_request_in_progress","message":"busy provider detail","resets_at":"2026-07-18T12:00:00Z"}\n\n',
      'event: error\ndata: {"code":"unknown_secret_error","message":"provider secret","resets_at":"2026-07-18T12:00:00Z"}\n\n',
    );

    expect(events).toStrictEqual([
      {
        code: 'free_quota_exhausted',
        message: SAFE_ERROR_MESSAGE,
        resets_at: '2026-07-18T12:00:00Z',
        type: 'error',
      },
      {
        code: 'free_tier_unavailable',
        message: SAFE_ERROR_MESSAGE,
        type: 'error',
      },
      {
        code: 'sponsored_request_in_progress',
        message: SAFE_ERROR_MESSAGE,
        type: 'error',
      },
      { code: 'agent_error', message: SAFE_ERROR_MESSAGE, type: 'error' },
    ]);
  });

  it('treats a bare data line as a token and un-escapes newlines', async () => {
    const events = await collect('data: прв ред\\nвтор ред\n\n');

    expect(events).toStrictEqual([token('прв ред\nвтор ред')]);
  });

  it('ignores unknown named events', async () => {
    const events = await collect('event: ping\ndata: {}\n\n', DONE_FRAME);

    expect(events).toStrictEqual([DONE]);
  });

  it('parses a thinking event into a thinking part', async () => {
    const events = await collect(
      'event: thinking\ndata: {"text":"размислувам"}\n\n',
      'event: token\ndata: {"text":"одговор"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      { text: 'размислувам', type: 'thinking' },
      token('одговор'),
      DONE,
    ]);
  });

  it('maps meta frames to camelCase diagnostics, including a timing frame after done', async () => {
    // Mirrors the real wire order: tokens meta before done, timing meta after done.
    const events = await collect(
      'event: meta\ndata: {"tokens":{"input":12,"output":34,"total":46,"cache_read":8,"reasoning":5},"cost":{"input_usd":0.001,"output_usd":0.002,"total_usd":0.003}}\n\n',
      DONE_FRAME,
      'event: meta\ndata: {"timing":{"first_event_ms":120.5,"ttft_ms":640.1,"model_ms":510.4,"model_turns":2,"tokens_per_sec":88.8,"tools":[{"name":"get_course","ms":130.2,"ok":true},{"name":7}],"total_ms":980.2,"thinking_ms":340,"candidate_count":8,"top_distance":0.1234,"spans":{"retrieval.embed":42.1}}}\n\n',
    );

    expect(events).toStrictEqual([
      {
        diagnostics: {
          cost: { inputUsd: 0.001, outputUsd: 0.002, totalUsd: 0.003 },
          tokens: {
            cached: 8,
            input: 12,
            output: 34,
            reasoning: 5,
            total: 46,
          },
        },
        type: 'meta',
      },
      DONE,
      {
        diagnostics: {
          candidateCount: 8,
          modelMs: 510.4,
          modelTurns: 2,
          serverFirstTextMs: 640.1,
          serverTotalMs: 980.2,
          serverTtftMs: 120.5,
          spans: { 'retrieval.embed': 42.1 },
          thinkingMs: 340,
          tokensPerSecond: 88.8,
          tools: [{ ms: 130.2, name: 'get_course' }],
          topDistance: 0.1234,
        },
        type: 'meta',
      },
    ]);
  });

  it('reads ttft_ms as the first event when the API sends no first_event_ms', async () => {
    const [event] = await collect(
      'event: meta\ndata: {"timing":{"ttft_ms":120.5}}\n\n',
    );

    expect(event).toMatchObject({
      diagnostics: { serverFirstTextMs: null, serverTtftMs: 120.5 },
    });
  });

  it('maps source frames to typed retrieved sources and drops malformed entries', async () => {
    const events = await collect(
      'event: sources\ndata: {"sources":[{"id":"q1","kind":"faq","title":"Упис","links":[{"label":"iKnow","url":"https://iknow.ukim.mk/"}],"snippet":"Упис преку iKnow."},{"id":"bad","kind":"unknown","title":"bad"},{"id":"c1","kind":"chunk","title":"Статут","authority_url":"https://www.finki.ukim.mk/documents/statute","current_status":"current","document_date":"2019-06-06","last_verified":"2026-08-31","section":"Член 12","chunk_index":4,"links":[{"label":"Статут","url":"https://raw.githubusercontent.com/finki-hub/documents/main/raw/statut_i_delovnik.pdf"}],"snippet":"Правила."}]}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      {
        sources: [
          {
            id: 'q1',
            kind: 'faq',
            links: [{ label: 'iKnow', url: 'https://iknow.ukim.mk/' }],
            snippet: 'Упис преку iKnow.',
            title: 'Упис',
          },
          {
            authorityUrl: 'https://www.finki.ukim.mk/documents/statute',
            chunkIndex: 4,
            currentStatus: 'current',
            documentDate: '2019-06-06',
            id: 'c1',
            kind: 'chunk',
            lastVerified: '2026-08-31',
            links: [
              {
                label: 'Статут',
                url: 'https://raw.githubusercontent.com/finki-hub/documents/main/raw/statut_i_delovnik.pdf',
              },
            ],
            section: 'Член 12',
            snippet: 'Правила.',
            title: 'Статут',
          },
        ],
        type: 'sources',
      },
      DONE,
    ]);
  });
});

describe('parseProtocolV2 web sources', () => {
  it('keeps web page sources', async () => {
    const events = await collect(
      'event: sources\ndata: {"sources":[{"id":"https://finki.ukim.mk/labs","kind":"web","title":"Лаборатории","document_date":"2026-10-03","ref":2,"links":[{"label":"Лаборатории","url":"https://finki.ukim.mk/labs"}],"snippet":"Зграда Б."}]}\n\n',
      DONE_FRAME,
    );

    expect(events[0]).toStrictEqual({
      sources: [
        {
          documentDate: '2026-10-03',
          id: 'https://finki.ukim.mk/labs',
          kind: 'web',
          links: [{ label: 'Лаборатории', url: 'https://finki.ukim.mk/labs' }],
          ref: 2,
          snippet: 'Зграда Б.',
          title: 'Лаборатории',
        },
      ],
      type: 'sources',
    });
  });
});

describe('parseProtocolV2 widgets', () => {
  it('keeps checked widgets and drops unknown or malformed ones', async () => {
    const events = await collect(
      'event: widget\ndata: {"id":"c1","widget":{"type":"announcements","board":"огласи","opened":true,"items":[{"id":7,"title":"Рок","url":"https://finki.ukim.mk/?p=7","published":"2026-11-03"}]}}\n\n',
      'event: widget\ndata: {"id":"c2","widget":{"type":"chart"}}\n\n',
      'event: widget\ndata: {"widget":{"type":"announcements","board":"огласи","items":[{"id":1,"title":"x","url":"https://finki.ukim.mk/"}]}}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      {
        id: 'c1',
        type: 'widget',
        widget: {
          board: 'огласи',
          items: [
            {
              id: 7,
              published: '2026-11-03',
              title: 'Рок',
              url: 'https://finki.ukim.mk/?p=7',
            },
          ],
          type: 'announcements',
        },
      },
      DONE,
    ]);
  });
});

/* eslint-enable camelcase -- end wire-contract fixtures. */

describe('parseProtocolV2 tool events', () => {
  it('parses tool_call and tool_result frames', async () => {
    const events = await collect(
      'event: tool_call\ndata: {"id":"c1","name":"search_knowledge_base","label":"Пребарувам: упис","input":{"query":"упис"}}\n\n',
      'event: tool_result\ndata: {"id":"c1","name":"search_knowledge_base","ok":true,"summary":"Пронајдени 4 извори"}\n\n',
      'event: tool_result\ndata: {"id":"c2","name":"search_knowledge_base","ok":false,"summary":"Пребарувањето не успеа"}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([
      {
        id: 'c1',
        input: { query: 'упис' },
        label: 'Пребарувам: упис',
        name: 'search_knowledge_base',
        type: 'tool_call',
      },
      {
        id: 'c1',
        name: 'search_knowledge_base',
        ok: true,
        summary: 'Пронајдени 4 извори',
        type: 'tool_result',
      },
      {
        id: 'c2',
        name: 'search_knowledge_base',
        ok: false,
        summary: 'Пребарувањето не успеа',
        type: 'tool_result',
      },
      DONE,
    ]);
  });

  it('defaults optional tool fields', async () => {
    const events = await collect(
      'event: tool_call\ndata: {"id":"c1","name":"get_course","input":[1]}\n\n',
      'event: tool_result\ndata: {"id":"c1","ok":true}\n\n',
    );

    expect(events).toStrictEqual([
      {
        id: 'c1',
        input: {},
        label: '',
        name: 'get_course',
        type: 'tool_call',
      },
      { id: 'c1', name: '', ok: true, summary: '', type: 'tool_result' },
    ]);
  });

  it('ignores malformed tool frames', async () => {
    const events = await collect(
      'event: tool_call\ndata: {"name":"search_knowledge_base","label":"x"}\n\n',
      'event: tool_call\ndata: {"id":"c1","label":"x"}\n\n',
      'event: tool_call\ndata: {"id":"","name":"search_knowledge_base"}\n\n',
      'event: tool_call\ndata: not json\n\n',
      'event: tool_result\ndata: {"id":"c1","ok":"yes"}\n\n',
      'event: tool_result\ndata: {"ok":true}\n\n',
      DONE_FRAME,
    );

    expect(events).toStrictEqual([DONE]);
  });
});
