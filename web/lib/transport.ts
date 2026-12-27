import { DefaultChatTransport } from 'ai';

import type { ModelId, MyUIMessage } from '@/lib/api-types';
import type {
  ActiveConversationStream,
  ChatConversationHistory,
  ChatSearchMessage,
  ChatSearchResult,
  ConversationRow,
} from '@/lib/conversation-types';

import { analytics } from '@/lib/analytics';
import { useUiStore } from '@/lib/ui-store';

export type ChatExtras = {
  embeddingsModel?: ModelId;
  maxTokens?: number;
  model: ModelId;
  reasoning?: boolean;
  temperature?: number;
  topP?: number;
};

export type StopChatStreamOptions = {
  readonly activeStreamId?: string;
};

export const buildChatTransport = (
  getExtras: () => ChatExtras,
): DefaultChatTransport<MyUIMessage> =>
  new DefaultChatTransport<MyUIMessage>({
    api: '/api/chat',
    prepareReconnectToStreamRequest: ({ id }) => ({
      api: `/api/chat/${encodeURIComponent(id)}/stream`,
    }),
    prepareSendMessagesRequest: ({ id, messageId, messages, trigger }) => ({
      body: {
        id,
        messageId,
        messages,
        trigger,
        ...getExtras(),
        posthogDistinctId: analytics.distinctId(),
        posthogSessionId: analytics.sessionId(),
        webSearch: useUiStore.getState().webSearch,
      },
    }),
  });

export class ChatConversationRequestError extends Error {
  readonly status: number;

  constructor(status: number, options?: ErrorOptions) {
    super('Chat conversation request failed', options);
    this.name = 'ChatConversationRequestError';
    this.status = status;
  }
}

export class DeleteChatConversationError extends Error {
  readonly status: number;

  constructor(status: number, options?: ErrorOptions) {
    super('Delete chat conversation failed', options);
    this.name = 'DeleteChatConversationError';
    this.status = status;
  }
}

export class StopChatStreamError extends Error {
  readonly status: number;

  constructor(status: number, options?: ErrorOptions) {
    super('Stop chat stream failed', options);
    this.name = 'StopChatStreamError';
    this.status = status;
  }
}

export const deleteChatConversation = async (
  conversationId: string,
): Promise<void> => {
  const response = await fetch(
    `/api/chat/${encodeURIComponent(conversationId)}`,
    {
      method: 'DELETE',
    },
  );

  if (!response.ok) {
    throw new DeleteChatConversationError(response.status);
  }
};

export const clearChatConversations = async (): Promise<void> => {
  const response = await fetch('/api/chat', { method: 'DELETE' });

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }
};

const parseConversations = (value: unknown): ConversationRow[] => {
  if (!Array.isArray(value)) {
    return [];
  }

  return value
    .map((item): ConversationRow | null => {
      if (typeof item !== 'object' || item === null) {
        return null;
      }
      const { id, model, pinned, title, updatedAt } = item as Record<
        string,
        unknown
      >;
      return typeof id !== 'string' ||
        (model !== null && typeof model !== 'string') ||
        (title !== null && typeof title !== 'string')
        ? null
        : {
            id,
            model,
            ...(pinned === true && { pinned }),
            title: title ?? 'New conversation',
            ...(typeof updatedAt === 'string' && { updatedAt }),
          };
    })
    .filter((conversation) => conversation !== null);
};

const MESSAGE_ROLES = new Set(['assistant', 'system', 'user']);
const TEXT_PART_TYPES = new Set(['reasoning', 'text']);

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null;

const isMessagePart = (value: unknown): value is Record<string, unknown> =>
  isRecord(value) &&
  typeof value['type'] === 'string' &&
  (!TEXT_PART_TYPES.has(value['type']) || typeof value['text'] === 'string');

const parseJsonOrNull = async (response: Response): Promise<unknown> => {
  try {
    return await response.json();
  } catch (error) {
    if (error instanceof SyntaxError) {
      return null;
    }
    throw error;
  }
};

const isUiMessage = (value: unknown): value is MyUIMessage => {
  if (!isRecord(value)) {
    return false;
  }
  const { id, parts, role } = value;
  return (
    typeof id === 'string' &&
    typeof role === 'string' &&
    MESSAGE_ROLES.has(role) &&
    Array.isArray(parts) &&
    parts.every(isMessagePart)
  );
};

const parseActiveStream = (value: unknown): ActiveConversationStream | null => {
  if (value === null || value === undefined || !isRecord(value)) {
    return null;
  }
  const { id, replacementMessageId = null } = value;
  const normalizedReplacementMessageId = replacementMessageId;
  return typeof id !== 'string' ||
    (normalizedReplacementMessageId !== null &&
      typeof normalizedReplacementMessageId !== 'string')
    ? null
    : { id, replacementMessageId: normalizedReplacementMessageId };
};

export const listChatConversations = async (): Promise<ConversationRow[]> => {
  const response = await fetch('/api/chat');

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }

  return parseConversations(await parseJsonOrNull(response));
};

const parseSearchMessage = (value: unknown): ChatSearchMessage | null => {
  if (!isRecord(value)) return null;
  const { createdAt, id, role } = value;
  if (typeof id !== 'string' || typeof createdAt !== 'string') {
    return null;
  }
  if (role !== 'assistant' && role !== 'user') {
    return null;
  }
  return { createdAt, id, role };
};

const parseSearchResult = (value: unknown): ChatSearchResult | null => {
  if (!isRecord(value)) return null;
  const {
    conversationId,
    conversationTitle,
    conversationUpdatedAt,
    message,
    snippet,
  } = value;
  if (
    typeof conversationId !== 'string' ||
    typeof conversationUpdatedAt !== 'string' ||
    (conversationTitle !== null && typeof conversationTitle !== 'string') ||
    (snippet !== null && typeof snippet !== 'string')
  ) {
    return null;
  }
  const parsedMessage = message === null ? null : parseSearchMessage(message);
  return message !== null && parsedMessage === null
    ? null
    : {
        conversationId,
        conversationTitle,
        conversationUpdatedAt,
        message: parsedMessage,
        snippet,
      };
};

const parseSearchResults = (value: unknown): ChatSearchResult[] =>
  isRecord(value) && Array.isArray(value['results'])
    ? value['results']
        .map(parseSearchResult)
        .filter((result): result is ChatSearchResult => result !== null)
    : [];

export const SEARCH_PAGE_SIZE = 20;

export const searchChatConversations = async (
  query: string,
  signal?: AbortSignal,
  offset = 0,
): Promise<ChatSearchResult[]> => {
  const params = new URLSearchParams({
    limit: String(SEARCH_PAGE_SIZE),
    offset: String(offset),
    q: query,
  });
  const response = await fetch(`/api/chat/search?${params.toString()}`, {
    signal,
  });

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }

  return parseSearchResults(await parseJsonOrNull(response));
};

export type SaveChatConversationInput = {
  readonly expectedTitle?: string;
  readonly id: string;
  readonly model?: string;
  readonly title?: string;
};

export const saveChatConversation = async ({
  expectedTitle,
  id,
  model,
  title,
}: SaveChatConversationInput): Promise<void> => {
  const response = await fetch(`/api/chat/${encodeURIComponent(id)}`, {
    body: JSON.stringify({
      ...(expectedTitle !== undefined && { expectedTitle }),
      ...(model !== undefined && { model }),
      ...(title !== undefined && { title }),
    }),
    headers: { 'content-type': 'application/json' },
    method: 'PATCH',
  });

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }
};

export const pinChatConversation = async (
  id: string,
  pinned: boolean,
): Promise<void> => {
  const response = await fetch(`/api/chat/${encodeURIComponent(id)}/pin`, {
    body: JSON.stringify({ pinned }),
    headers: { 'content-type': 'application/json' },
    method: 'PUT',
  });

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }
};

const parseConversationHistory = (
  value: unknown,
): ChatConversationHistory | null => {
  if (typeof value !== 'object' || value === null) {
    return null;
  }
  const { conversation, messages } = value as Record<string, unknown>;
  if (typeof conversation !== 'object' || conversation === null) {
    return null;
  }
  const { activeStream, id, model, title } = conversation as Record<
    string,
    unknown
  >;
  if (
    typeof id !== 'string' ||
    (model !== null && typeof model !== 'string') ||
    (title !== null && typeof title !== 'string') ||
    !Array.isArray(messages) ||
    !messages.every(isUiMessage)
  ) {
    return null;
  }
  return {
    conversation: {
      activeStream: parseActiveStream(activeStream),
      id,
      model,
      title: title ?? 'New conversation',
    },
    messages,
  };
};

export const loadChatConversationHistory = async (
  conversationId: string,
): Promise<ChatConversationHistory | null> => {
  const response = await fetch(
    `/api/chat/${encodeURIComponent(conversationId)}/history`,
  );

  if (!response.ok) {
    throw new ChatConversationRequestError(response.status);
  }

  const body = await parseJsonOrNull(response);
  return parseConversationHistory(body);
};

export const stopChatStream = async (
  conversationId: string,
  options?: StopChatStreamOptions,
): Promise<void> => {
  const init: RequestInit =
    options === undefined
      ? { method: 'POST' }
      : {
          body: JSON.stringify(options),
          headers: { 'content-type': 'application/json' },
          method: 'POST',
        };
  const response = await fetch(
    `/api/chat/${encodeURIComponent(conversationId)}/stop`,
    init,
  );

  if (!response.ok) {
    throw new StopChatStreamError(response.status);
  }
};
