import type {
  ChatErrorCode,
  MessageDiagnostics,
  RetrievedSource,
  RetrievedSourceKind,
  RetrievedSourceLink,
} from '@/lib/api-types';

import { type ChatWidget, parseWidget } from '@/lib/widgets';

/* eslint-disable camelcase -- SSE fields mirror the Python wire contract. */

export type ParsedEvent =
  | { code: ChatErrorCode; message: string; resets_at?: string; type: 'error' }
  | { diagnostics: MessageDiagnostics; type: 'meta' }
  | {
      id: string;
      input: Record<string, unknown>;
      label: string;
      name: string;
      type: 'tool_call';
    }
  | {
      id: string;
      name: string;
      ok: boolean;
      summary: string;
      type: 'tool_result';
    }
  | { id: string; type: 'widget'; widget: ChatWidget }
  | {
      label: string;
      stage?: string;
      state: string;
      tool?: string;
      type: 'status';
    }
  | { sources: readonly RetrievedSource[]; type: 'sources' }
  | { text: string; type: 'thinking' }
  | { text: string; type: 'token' }
  | { type: 'done' }
  | { type: 'reset' };

export type SseSource =
  AsyncIterable<string | Uint8Array> | ReadableStream<Uint8Array>;

const ERROR_CODES: ReadonlySet<ChatErrorCode> = new Set([
  'agent_error',
  'credential_required',
  'free_quota_exhausted',
  'free_tier_unavailable',
  'interrupted',
  'no_answer',
  'sponsored_request_in_progress',
]);
const SAFE_ERROR_MESSAGE = 'Request failed';

const TRAILING_CR = /\r$/u;
const LEADING_SPACE = /^ /u;

const toErrorCode = (value: unknown): ChatErrorCode =>
  ERROR_CODES.has(value as ChatErrorCode)
    ? (value as ChatErrorCode)
    : 'agent_error';

const toResetAt = (code: ChatErrorCode, value: unknown): string | undefined => {
  if (code !== 'free_quota_exhausted' || typeof value !== 'string') {
    return undefined;
  }

  return value.length > 0 ? value : undefined;
};

const asString = (value: unknown): string =>
  typeof value === 'string' ? value : '';

const unescapeNewlines = (text: string): string =>
  text.replaceAll(String.raw`\n`, '\n');

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const asNumberOrNull = (value: unknown): null | number =>
  typeof value === 'number' ? value : null;

const SOURCE_KINDS: readonly unknown[] = [
  'chunk',
  'faq',
  'web',
] satisfies RetrievedSourceKind[];

const toSourceKind = (value: unknown): null | RetrievedSourceKind =>
  SOURCE_KINDS.includes(value) ? (value as RetrievedSourceKind) : null;

const toSourceLinks = (value: unknown): readonly RetrievedSourceLink[] => {
  if (!Array.isArray(value)) {
    return [];
  }

  const links: RetrievedSourceLink[] = [];

  for (const item of value) {
    if (!isRecord(item)) {
      continue;
    }

    const label = item['label'];
    const url = item['url'];

    if (typeof label === 'string' && typeof url === 'string') {
      links.push({ label, url });
    }
  }

  return links;
};

const toSources = (
  obj: Record<string, unknown>,
): readonly RetrievedSource[] => {
  const rawSources = obj['sources'];

  if (!Array.isArray(rawSources)) {
    return [];
  }

  const sources: RetrievedSource[] = [];

  for (const item of rawSources) {
    if (!isRecord(item)) {
      continue;
    }

    const id = item['id'];
    const kind = toSourceKind(item['kind']);
    const title = item['title'];

    if (typeof id !== 'string' || kind === null || typeof title !== 'string') {
      continue;
    }

    const links = toSourceLinks(item['links']);

    sources.push({
      id,
      kind,
      title,
      ...(typeof item['authority_url'] === 'string' && {
        authorityUrl: item['authority_url'],
      }),
      ...(typeof item['chunk_index'] === 'number' && {
        chunkIndex: item['chunk_index'],
      }),
      ...(typeof item['current_status'] === 'string' && {
        currentStatus: item['current_status'],
      }),
      ...(typeof item['document_date'] === 'string' && {
        documentDate: item['document_date'],
      }),
      ...(typeof item['last_verified'] === 'string' && {
        lastVerified: item['last_verified'],
      }),
      ...(typeof item['ref'] === 'number' &&
        Number.isSafeInteger(item['ref']) &&
        item['ref'] > 0 && { ref: item['ref'] }),
      ...(typeof item['section'] === 'string' && { section: item['section'] }),
      ...(typeof item['snippet'] === 'string' && { snippet: item['snippet'] }),
      ...(links.length > 0 && { links }),
    });
  }

  return sources;
};

const toSpans = (value: unknown): Record<string, number> => {
  if (!isRecord(value)) {
    return {};
  }

  const spans: Record<string, number> = {};

  for (const [name, ms] of Object.entries(value)) {
    if (typeof ms === 'number') {
      spans[name] = ms;
    }
  }

  return spans;
};

const toToolTimings = (
  value: unknown,
): NonNullable<MessageDiagnostics['tools']> => {
  const items: readonly unknown[] = Array.isArray(value) ? value : [];
  const tools: Array<{ ms: number; name: string }> = [];

  for (const item of items) {
    if (
      isRecord(item) &&
      typeof item['name'] === 'string' &&
      typeof item['ms'] === 'number'
    ) {
      tools.push({ ms: item['ms'], name: item['name'] });
    }
  }

  return tools;
};

// A `meta` frame carries timing OR tokens (emitted from different API layers), so each
// section is mapped only when present and the two halves are deep-merged downstream.
const toDiagnostics = (obj: Record<string, unknown>): MessageDiagnostics => {
  const diagnostics: MessageDiagnostics = {};
  const timing = obj['timing'];

  if (isRecord(timing)) {
    // An API without `first_event_ms` still sends the first event as `ttft_ms`.
    const firstEventMs = asNumberOrNull(timing['first_event_ms']);
    const ttftMs = asNumberOrNull(timing['ttft_ms']);
    diagnostics.serverTtftMs = firstEventMs ?? ttftMs;
    diagnostics.serverFirstTextMs = firstEventMs === null ? null : ttftMs;
    diagnostics.modelMs = asNumberOrNull(timing['model_ms']);
    diagnostics.modelTurns = asNumberOrNull(timing['model_turns']);
    diagnostics.tokensPerSecond = asNumberOrNull(timing['tokens_per_sec']);
    diagnostics.tools = toToolTimings(timing['tools']);
    diagnostics.serverTotalMs = asNumberOrNull(timing['total_ms']);
    diagnostics.thinkingMs = asNumberOrNull(timing['thinking_ms']);
    diagnostics.candidateCount = asNumberOrNull(timing['candidate_count']);
    diagnostics.topDistance = asNumberOrNull(timing['top_distance']);
    diagnostics.spans = toSpans(timing['spans']);
  }

  const tokens = obj['tokens'];

  if (isRecord(tokens)) {
    const { cache_read: cached, input, output, reasoning, total } = tokens;

    if (
      typeof input === 'number' &&
      typeof output === 'number' &&
      typeof total === 'number'
    ) {
      diagnostics.tokens = {
        input,
        output,
        total,
        ...(typeof cached === 'number' && { cached }),
        ...(typeof reasoning === 'number' && { reasoning }),
      };
    }
  }

  const cost = obj['cost'];

  if (isRecord(cost)) {
    const inputUsd = cost['input_usd'];
    const outputUsd = cost['output_usd'];
    const totalUsd = cost['total_usd'];

    if (
      typeof inputUsd === 'number' &&
      typeof outputUsd === 'number' &&
      typeof totalUsd === 'number'
    ) {
      diagnostics.cost = { inputUsd, outputUsd, totalUsd };
    }
  }

  return diagnostics;
};

const toStringChunks = async function* (
  source: SseSource,
): AsyncGenerator<string> {
  const decoder = new TextDecoder();

  if (source instanceof ReadableStream) {
    const reader = source.getReader();

    try {
      for (;;) {
        const { done, value } = await reader.read();

        if (done) {
          break;
        }

        yield decoder.decode(value, { stream: true });
      }

      const tail = decoder.decode();

      if (tail) {
        yield tail;
      }
    } finally {
      reader.releaseLock();
    }

    return;
  }

  for await (const chunk of source) {
    yield typeof chunk === 'string'
      ? chunk
      : decoder.decode(chunk, { stream: true });
  }

  const iterableTail = decoder.decode();

  if (iterableTail) {
    yield iterableTail;
  }
};

type Frame = { dataRaw: string; eventName: null | string };

const splitFrame = (frame: string): Frame => {
  let eventName: null | string = null;
  const dataLines: string[] = [];

  for (const rawLine of frame.split('\n')) {
    const line = rawLine.replace(TRAILING_CR, '');

    if (line === '' || line.startsWith(':')) {
      continue;
    }

    if (line.startsWith('event:')) {
      eventName = line.slice('event:'.length).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice('data:'.length).replace(LEADING_SPACE, ''));
    }
  }

  return { dataRaw: dataLines.join('\n'), eventName };
};

const isNonEmptyString = (value: unknown): value is string =>
  typeof value === 'string' && value.length > 0;

const toToolCall = (obj: Record<string, unknown>): null | ParsedEvent => {
  const { id, input, label, name } = obj;

  if (!isNonEmptyString(id) || !isNonEmptyString(name)) {
    return null;
  }

  return {
    id,
    input: isRecord(input) ? input : {},
    label: asString(label),
    name,
    type: 'tool_call',
  };
};

const toToolResult = (obj: Record<string, unknown>): null | ParsedEvent => {
  const { id, name, ok, summary } = obj;

  return typeof ok === 'boolean' && isNonEmptyString(id)
    ? {
        id,
        name: asString(name),
        ok,
        summary: asString(summary),
        type: 'tool_result',
      }
    : null;
};

const buildEvent = (
  eventName: string,
  obj: Record<string, unknown>,
): null | ParsedEvent => {
  switch (eventName) {
    case 'done':
      return { type: 'done' };
    case 'error': {
      const code = toErrorCode(obj['code']);
      const resetsAt = toResetAt(code, obj['resets_at']);

      return {
        code,
        message: SAFE_ERROR_MESSAGE,
        ...(resetsAt !== undefined && { resets_at: resetsAt }),
        type: 'error',
      };
    }
    case 'meta':
      return { diagnostics: toDiagnostics(obj), type: 'meta' };
    case 'reset':
      return { type: 'reset' };
    case 'sources':
      return { sources: toSources(obj), type: 'sources' };
    case 'status':
      return {
        label: asString(obj['label']),
        state: asString(obj['state']),
        type: 'status',
        ...(typeof obj['stage'] === 'string' && { stage: obj['stage'] }),
        ...(typeof obj['tool'] === 'string' && { tool: obj['tool'] }),
      };
    case 'thinking':
      return { text: asString(obj['text']), type: 'thinking' };
    case 'token':
      return { text: asString(obj['text']), type: 'token' };
    case 'tool_call':
      return toToolCall(obj);
    case 'tool_result':
      return toToolResult(obj);
    case 'widget': {
      const widget = parseWidget(obj['widget']);
      const id = obj['id'];

      return widget !== null && typeof id === 'string' && id.length > 0
        ? { id, type: 'widget', widget }
        : null;
    }
    default:
      return null;
  }
};

const parseFrame = (frame: string): null | ParsedEvent => {
  const { dataRaw, eventName } = splitFrame(frame);

  if (eventName === null && dataRaw.length === 0) {
    return null;
  }

  if (eventName === null) {
    return { text: unescapeNewlines(dataRaw), type: 'token' };
  }

  let parsed: unknown = {};

  if (dataRaw.length > 0) {
    try {
      parsed = JSON.parse(dataRaw);
    } catch {
      if (eventName === 'token') {
        return { text: unescapeNewlines(dataRaw), type: 'token' };
      }

      parsed = {};
    }
  }

  return buildEvent(eventName, (parsed ?? {}) as Record<string, unknown>);
};

export const parseProtocolV2 = async function* (
  source: SseSource,
): AsyncGenerator<ParsedEvent, void, unknown> {
  let buffer = '';

  for await (const chunk of toStringChunks(source)) {
    buffer = (buffer + chunk).replaceAll('\r\n', '\n');

    let sepIndex = buffer.indexOf('\n\n');

    while (sepIndex !== -1) {
      const frame = buffer.slice(0, sepIndex);

      buffer = buffer.slice(sepIndex + 2);

      const ev = parseFrame(frame);

      if (ev) {
        yield ev;
      }

      sepIndex = buffer.indexOf('\n\n');
    }
  }

  const tail = buffer.replaceAll('\r\n', '\n').trim();

  if (!tail) {
    return;
  }

  const tailEvent = parseFrame(tail);
  if (tailEvent) {
    yield tailEvent;
  }
};

/* eslint-enable camelcase -- end wire-contract fields. */
