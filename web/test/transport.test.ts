import { afterEach, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage } from '@/lib/api-types';

import {
  buildChatTransport,
  type ChatExtras,
  deleteChatConversation,
  DeleteChatConversationError,
  listChatConversations,
  loadChatConversationHistory,
  stopChatStream,
  StopChatStreamError,
} from '@/lib/transport';
import { useUiStore } from '@/lib/ui-store';

vi.mock('posthog-js', () => ({
  posthog: {
    // eslint-disable-next-line camelcase -- PostHog SDK method name.
    get_distinct_id: () => 'browser-distinct-id',
    // eslint-disable-next-line camelcase -- PostHog SDK method name.
    get_session_id: () => 'session-test-id',
  },
}));

afterEach(() => {
  vi.unstubAllGlobals();
});

const SUBMIT = 'submit-message' as const;
const ACTIVE_STREAM_ID = '018f0f36-2b1d-7cc0-a50b-5f2d90c91d22';
const GPT_MODEL = 'gpt-5.4-mini';

type PrepareArgs = {
  id: string;
  messageId?: string;
  messages: MyUIMessage[];
  trigger: 'regenerate-message' | 'submit-message';
};

type PrepareTransport = {
  prepareReconnectToStreamRequest: (args: { id: string }) => {
    api?: string;
    headers?: HeadersInit;
  };
  prepareSendMessagesRequest: (args: PrepareArgs) => {
    body: Record<string, unknown>;
  };
};

const getPrepare = (extras: ChatExtras) => {
  const transport = buildChatTransport(
    () => extras,
  ) as unknown as PrepareTransport;

  return transport.prepareSendMessagesRequest.bind(transport);
};

const sampleMessages: MyUIMessage[] = [
  { id: 'u1', parts: [{ text: 'здраво', type: 'text' }], role: 'user' },
];

describe('buildChatTransport', () => {
  it('puts messages, id, trigger, and extras into the request body', () => {
    const prepare = getPrepare({
      model: 'claude-sonnet-5-5',
      temperature: 0.3,
    });
    const { body } = prepare({
      id: 'conv-1',
      messageId: 'm-1',
      messages: sampleMessages,
      trigger: SUBMIT,
    });

    expect(body).toMatchObject({
      id: 'conv-1',
      messageId: 'm-1',
      messages: sampleMessages,
      model: 'claude-sonnet-5-5',
      posthogDistinctId: 'browser-distinct-id',
      posthogSessionId: 'session-test-id',
      temperature: 0.3,
      trigger: SUBMIT,
    });
    expect(body).not.toHaveProperty('userId');
  });

  it('sends the saved web search setting at send time', () => {
    const prepare = getPrepare({ model: GPT_MODEL });
    const send = () =>
      prepare({ id: 'c', messages: sampleMessages, trigger: SUBMIT }).body;

    useUiStore.setState({ webSearch: false });

    expect(send()).toMatchObject({ webSearch: false });

    useUiStore.setState({ webSearch: true });

    expect(send()).toMatchObject({ webSearch: true });

    useUiStore.setState({ webSearch: false });
  });

  it('forwards all sampling params when present', () => {
    const prepare = getPrepare({
      embeddingsModel: 'BAAI/bge-m3',
      maxTokens: 2_048,
      model: GPT_MODEL,
      temperature: 0.5,
      topP: 0.9,
    });
    const { body } = prepare({
      id: 'c',
      messages: sampleMessages,
      trigger: SUBMIT,
    });

    expect(body).toMatchObject({
      embeddingsModel: 'BAAI/bge-m3',
      maxTokens: 2_048,
      model: GPT_MODEL,
      temperature: 0.5,
      topP: 0.9,
    });
  });

  it('reads extras lazily for regeneration (picks up the current model)', () => {
    let model = 'model-a';
    const transport = buildChatTransport(() => ({
      model,
    })) as unknown as PrepareTransport;
    const first = transport.prepareSendMessagesRequest({
      id: 'c',
      messages: sampleMessages,
      trigger: SUBMIT,
    });

    expect((first.body as { model: string }).model).toBe('model-a');

    model = 'model-b';

    const second = transport.prepareSendMessagesRequest({
      id: 'c',
      messages: sampleMessages,
      trigger: 'regenerate-message',
    });

    expect((second.body as { model: string }).model).toBe('model-b');
    expect(second.body['trigger']).toBe('regenerate-message');
  });

  it('prepares resume requests with only the conversation stream URL', () => {
    const transport = buildChatTransport(() => ({
      model: 'model-a',
    })) as unknown as PrepareTransport;

    const request = transport.prepareReconnectToStreamRequest({ id: 'conv-7' });

    expect(request.api).toBe('/api/chat/conv-7/stream');
    expect(request.headers).toBeUndefined();
  });

  it('calls the explicit stop endpoint without client ownership headers', async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response(null));
    vi.stubGlobal('fetch', fetchMock);

    await stopChatStream('conv-7', {
      activeStreamId: ACTIVE_STREAM_ID,
    });

    expect(fetchMock).toHaveBeenCalledWith('/api/chat/conv-7/stop', {
      body: JSON.stringify({
        activeStreamId: ACTIVE_STREAM_ID,
      }),
      headers: { 'content-type': 'application/json' },
      method: 'POST',
    });
  });

  it('throws when the explicit stop endpoint rejects the request', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn<typeof fetch>()
        .mockResolvedValue(new Response(null, { status: 500 })),
    );

    await expect(stopChatStream('conv-7')).rejects.toBeInstanceOf(
      StopChatStreamError,
    );
    await expect(stopChatStream('conv-7')).rejects.toMatchObject({
      status: 500,
    });
  });

  it('calls the conversation delete endpoint without client ownership headers', async () => {
    const fetchMock = vi
      .fn<typeof fetch>()
      .mockResolvedValue(new Response(null));
    vi.stubGlobal('fetch', fetchMock);

    await deleteChatConversation('conv-7');

    expect(fetchMock).toHaveBeenCalledWith('/api/chat/conv-7', {
      method: 'DELETE',
    });
  });

  it('throws when the conversation delete endpoint rejects the request', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn<typeof fetch>()
        .mockResolvedValue(new Response(null, { status: 403 })),
    );

    await expect(deleteChatConversation('conv-7')).rejects.toBeInstanceOf(
      DeleteChatConversationError,
    );
    await expect(deleteChatConversation('conv-7')).rejects.toMatchObject({
      status: 403,
    });
  });

  it('loads valid server conversation history', async () => {
    const messages: MyUIMessage[] = [
      {
        id: 'u1',
        parts: [{ text: 'Stored question', type: 'text' }],
        role: 'user',
      },
      {
        id: 'a1',
        parts: [{ text: 'Stored answer', type: 'text' }],
        role: 'assistant',
      },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json({
          conversation: { id: 'conv-7', model: null, title: null },
          messages,
        }),
      ),
    );

    await expect(loadChatConversationHistory('conv-7')).resolves.toStrictEqual({
      conversation: {
        activeStream: null,
        id: 'conv-7',
        model: null,
        title: 'New conversation',
      },
      messages,
    });
  });

  it('normalizes an omitted active-stream replacement id to null', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json({
          conversation: {
            activeStream: { id: ACTIVE_STREAM_ID },
            id: 'conv-7',
            model: null,
            title: null,
          },
          messages: [],
        }),
      ),
    );

    await expect(loadChatConversationHistory('conv-7')).resolves.toMatchObject({
      conversation: {
        activeStream: {
          id: ACTIVE_STREAM_ID,
          replacementMessageId: null,
        },
      },
    });
  });

  it('returns an empty conversation list when the server returns invalid JSON', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        new Response('not-json', {
          headers: { 'content-type': 'application/json' },
        }),
      ),
    );

    await expect(listChatConversations()).resolves.toStrictEqual([]);
  });

  it('keeps the pinned flag only when it is true', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json([
          { id: 'a', model: null, pinned: true, title: 'A' },
          { id: 'b', model: null, pinned: false, title: 'B' },
        ]),
      ),
    );

    await expect(listChatConversations()).resolves.toStrictEqual([
      { id: 'a', model: null, pinned: true, title: 'A' },
      { id: 'b', model: null, title: 'B' },
    ]);
  });

  it('returns null when conversation history JSON cannot be parsed', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        new Response('not-json', {
          headers: { 'content-type': 'application/json' },
        }),
      ),
    );

    await expect(loadChatConversationHistory('conv-7')).resolves.toBeNull();
  });

  it('throws a typed request error when conversation history is unavailable', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn<typeof fetch>()
        .mockResolvedValue(new Response(null, { status: 503 })),
    );

    await expect(loadChatConversationHistory('conv-7')).rejects.toMatchObject({
      name: 'ChatConversationRequestError',
      status: 503,
    });
  });

  it('rejects malformed server conversation history messages', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json({
          conversation: { id: 'conv-7', model: null, title: null },
          messages: [{ parts: [], role: 'user' }],
        }),
      ),
    );

    await expect(loadChatConversationHistory('conv-7')).resolves.toBeNull();
  });

  it('rejects server history with text-like parts missing text', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json({
          conversation: { id: 'conv-7', model: null, title: null },
          messages: [
            { id: 'u1', parts: [{ type: 'text' }], role: 'user' },
            { id: 'a1', parts: [{ type: 'reasoning' }], role: 'assistant' },
          ],
        }),
      ),
    );

    await expect(loadChatConversationHistory('conv-7')).resolves.toBeNull();
  });
});

describe('loadChatConversationHistory', () => {
  it('preserves legacy model provenance in loaded conversation messages', async () => {
    const legacyModel = 'claude-sonnet-5';
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(
        Response.json({
          conversation: {
            activeStream: null,
            id: 'legacy-chat',
            model: legacyModel,
            title: 'Old chat',
          },
          messages: [
            {
              id: 'legacy-answer',
              metadata: { inferenceModel: legacyModel, responseId: 'r-old' },
              parts: [{ text: 'Historic answer', type: 'text' }],
              role: 'assistant',
            },
          ],
        }),
      ),
    );

    const history = await loadChatConversationHistory('legacy-chat');

    expect(history?.conversation.model).toBe(legacyModel);
    expect(history?.messages[0]?.metadata?.inferenceModel).toBe(legacyModel);
  });
});
