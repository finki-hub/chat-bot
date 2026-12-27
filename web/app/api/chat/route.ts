import { createUIMessageStream, createUIMessageStreamResponse } from 'ai';
import { after } from 'next/server';

import type {
  ChatRequestBody,
  ConversationTurn,
  MyUIMessage,
} from '@/lib/api-types';

import {
  AuthenticationRequiredError,
  getAuthenticatedChatUserId,
} from '@/lib/authenticated-chat-user';
import {
  assistantState,
  lastUserMessageForState,
  persistedTurns,
  retainedServerMessageIdsForRegeneration,
  storedMessageIds,
} from '@/lib/chat-route-state';
import {
  type ChatStateClient,
  type ChatStateJsonValue,
  ChatStateRequestError,
  createChatStateClient,
} from '@/lib/chat-state-client';
import {
  clearChatActiveStream,
  finishChatStream,
  registerPendingChatStream,
  startResumableChatStream,
} from '@/lib/chat-stream-lifecycle';
import {
  type ChatClientBody,
  currentUserMessageForRequest,
  toChatRequestBody,
  translateToUiStream,
  type UiStreamMeta,
} from '@/lib/chat-translate';
import { requestUpstreamChatStream } from '@/lib/chat-upstream';
import { joinText } from '@/lib/message-parts';
import { activeChatProducers } from '@/lib/resumable-stream-context';
import { getChosenLanguage } from '@/lib/server-language';
import { parseProtocolV2 } from '@/lib/sse';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

const SSE_CONTENT_TYPE = 'text/event-stream';
const USER_ID_FIELD = 'user_id';

type AssistantPersistence = {
  readonly assistantMessageId: string;
  readonly chatState: ChatStateClient;
  readonly conversationId: string;
  readonly meta: UiStreamMeta;
  readonly regenerationReplacement: null | RegenerationReplacement;
  readonly responseMessage: MyUIMessage;
  readonly streamId: string;
  readonly userId: string;
};

type ConversationSummary = {
  readonly id: string;
  readonly model: null | string;
  readonly pinned: boolean;
  readonly title: null | string;
  readonly updatedAt?: string;
};

type RegenerationReplacement = {
  readonly messageId: string;
  readonly retainedMessageIds: readonly string[];
};

type ResumableChatClientBody = ChatClientBody & {
  readonly id?: string;
};

const readDetail = (): string => 'Request failed';

const errorResponse = (meta: UiStreamMeta, code: string, message: string) => {
  const stream = createUIMessageStream<MyUIMessage>({
    execute: ({ writer }) => {
      writer.write({ messageMetadata: meta, type: 'start' });
      writer.write({
        data: { code, message },
        transient: true,
        type: 'data-error',
      });
    },
  });

  return createUIMessageStreamResponse({ stream });
};

const unauthenticated = (): Response =>
  Response.json({ error: 'Authentication required' }, { status: 401 });

const empty = (status: number): Response => new Response(null, { status });

const conversationSummary = (conversation: {
  readonly id: string;
  readonly model?: null | string;
  readonly pinned_at?: null | string;
  readonly title?: null | string;
  readonly updated_at?: string;
}): ConversationSummary => ({
  id: conversation.id,
  model: conversation.model ?? null,
  pinned: typeof conversation.pinned_at === 'string',
  title: conversation.title ?? null,
  ...(conversation.updated_at !== undefined && {
    updatedAt: conversation.updated_at,
  }),
});

const requiredText = (value: string | undefined): null | string =>
  value === undefined || value.length === 0 ? null : value;

const regeneratedMessageId = (body: ResumableChatClientBody): null | string =>
  body.trigger === 'regenerate-message' &&
  typeof body.messageId === 'string' &&
  body.messageId.length > 0
    ? body.messageId
    : null;

// Stores the question. An edited question resends an existing user message
// (the SDK trims what followed it), so the stored answers after it are dropped
// first; a brand-new message, or the last stored one, has nothing to prune.
const saveQuestion = async ({
  body,
  chatState,
  conversationId,
  messages,
  userId,
  userMessage,
}: {
  body: ResumableChatClientBody;
  chatState: ChatStateClient;
  conversationId: string;
  messages: readonly ChatStateJsonValue[];
  userId: string;
  userMessage: { content: string; id: string };
}): Promise<void> => {
  const userMessageId = userMessage.id;
  const storedIds = storedMessageIds(messages);
  const index = storedIds.indexOf(userMessageId);
  const hasFollowing = index !== -1 && index < storedIds.length - 1;

  if (
    hasFollowing &&
    body.trigger === 'submit-message' &&
    body.messageId === userMessageId
  ) {
    await chatState.pruneAfterUserMessage({
      conversationId,
      messageId: userMessageId,
      userId,
    });
  }
  await chatState.upsertUserMessage({
    content: userMessage.content,
    conversationId,
    messageId: userMessageId,
    userId,
  });
};

const regenerationReplacementFor = (
  messageId: null | string,
  retainedMessageIds: null | readonly string[],
): null | RegenerationReplacement =>
  messageId === null || retainedMessageIds === null
    ? null
    : { messageId, retainedMessageIds };

// Null when nothing is regenerated, undefined when the regenerated answer is unknown.
const resolveRegeneration = (
  messages: Parameters<typeof retainedServerMessageIdsForRegeneration>[0],
  regeneratedAssistantId: null | string,
): null | RegenerationReplacement | undefined => {
  if (regeneratedAssistantId === null) {
    return null;
  }
  const retainedMessageIds = retainedServerMessageIdsForRegeneration(
    messages,
    regeneratedAssistantId,
  );

  return (
    regenerationReplacementFor(regeneratedAssistantId, retainedMessageIds) ??
    undefined
  );
};

const upstreamMessagesFor = (
  trustedHistory: readonly ConversationTurn[],
  currentMessages: readonly ConversationTurn[],
  regenerationReplacement: null | RegenerationReplacement,
): readonly ConversationTurn[] =>
  regenerationReplacement === null
    ? [...trustedHistory, ...currentMessages]
    : trustedHistory;

const isStalePersistenceError = (error: unknown): boolean =>
  error instanceof ChatStateRequestError && error.status === 404;

const persistAssistantMessage = async ({
  assistantMessageId,
  chatState,
  conversationId,
  meta,
  regenerationReplacement,
  responseMessage,
  streamId,
  userId,
}: AssistantPersistence): Promise<void> => {
  const content = joinText(responseMessage).trim();
  if (content.length === 0) {
    return;
  }
  const { metadata, parts } = assistantState(responseMessage, meta);

  try {
    if (regenerationReplacement === null) {
      await chatState.upsertAssistantMessage({
        content,
        conversationId,
        messageId: assistantMessageId,
        metadata,
        parts,
        responseId: streamId,
        streamId,
        userId,
      });
      return;
    }
    await chatState.replaceAssistantMessage({
      content,
      conversationId,
      messageId: regenerationReplacement.messageId,
      metadata,
      parts,
      responseId: streamId,
      retainedMessageIds: regenerationReplacement.retainedMessageIds,
      streamId,
      userId,
    });
  } catch (error) {
    if (!isStalePersistenceError(error)) {
      throw error;
    }
  }
};

export const GET = async (): Promise<Response> => {
  const chatState = createChatStateClient();

  try {
    const userId = await getAuthenticatedChatUserId();
    const conversations = await chatState.listConversations({ userId });

    return Response.json(conversations.map(conversationSummary));
  } catch (error) {
    if (error instanceof AuthenticationRequiredError) {
      return unauthenticated();
    }
    if (error instanceof ChatStateRequestError) {
      return empty(error.status);
    }

    throw error;
  }
};

export const DELETE = async (): Promise<Response> => {
  const chatState = createChatStateClient();

  try {
    const userId = await getAuthenticatedChatUserId();
    await chatState.clearConversations({ userId });

    return empty(204);
  } catch (error) {
    if (error instanceof AuthenticationRequiredError) {
      return unauthenticated();
    }
    if (error instanceof ChatStateRequestError) {
      return empty(error.status);
    }

    throw error;
  }
};

export const POST = async (req: Request): Promise<Response> => {
  try {
    const clientBody = (await req.json()) as ResumableChatClientBody;
    const chatBody = toChatRequestBody(clientBody);
    const inferenceModel = chatBody.inference_model;
    const conversationId = requiredText(clientBody.id);
    const regeneratedAssistantId = regeneratedMessageId(clientBody);
    const userId = await getAuthenticatedChatUserId();
    const userMessage = lastUserMessageForState(
      currentUserMessageForRequest(clientBody),
    );

    if (conversationId === null || userMessage === null) {
      return errorResponse(
        { inferenceModel },
        'malformed_input',
        'Missing conversation id or user message',
      );
    }

    const chatState = createChatStateClient();

    await chatState.upsertConversation({
      conversationId,
      ...(inferenceModel !== undefined && { model: inferenceModel }),
      userId,
    });
    const loadedConversation = await chatState.loadConversation({
      conversationId,
      userId,
    });
    const regenerationReplacement = resolveRegeneration(
      loadedConversation.messages,
      regeneratedAssistantId,
    );
    if (regenerationReplacement === undefined) {
      return errorResponse(
        { inferenceModel },
        'malformed_input',
        'Regenerated message not found',
      );
    }
    const replacementMessageId = regenerationReplacement?.messageId ?? null;
    const trustedHistory = persistedTurns(
      loadedConversation.messages,
      replacementMessageId ?? userMessage.id,
      chatBody.messages.length,
    );
    const upstreamMessages = upstreamMessagesFor(
      trustedHistory,
      chatBody.messages,
      regenerationReplacement,
    );
    await saveQuestion({
      body: clientBody,
      chatState,
      conversationId,
      messages: loadedConversation.messages,
      userId,
      userMessage,
    });
    const upstreamController = new AbortController();
    const streamId = crypto.randomUUID();

    await registerPendingChatStream({
      chatState,
      conversationId,
      replacementMessageId,
      streamId,
      upstreamController,
      userId,
    });
    const cleanupPendingStream = async (): Promise<void> => {
      upstreamController.abort();
      await finishChatStream({ chatState, conversationId, streamId, userId });
    };

    const language = await getChosenLanguage();
    const upstreamPayload = {
      ...chatBody,
      ...(language !== undefined && { language }),
      messages: upstreamMessages,
      [USER_ID_FIELD]: userId,
    } satisfies ChatRequestBody & { user_id: string };
    let upstream: Response;
    try {
      upstream = await requestUpstreamChatStream({
        conversationId: loadedConversation.conversation.id,
        payload: upstreamPayload,
        posthogDistinctId: clientBody.posthogDistinctId,
        posthogSessionId: clientBody.posthogSessionId,
        signal: upstreamController.signal,
        streamId,
        userId,
      });
    } catch (error) {
      await cleanupPendingStream();
      throw error;
    }

    const contentType = upstream.headers.get('content-type') ?? '';

    if (!upstream.ok || !contentType.includes(SSE_CONTENT_TYPE)) {
      const message = readDetail();

      await cleanupPendingStream();

      return errorResponse({ inferenceModel }, 'pre_stream', message);
    }

    const upstreamResponseId = upstream.headers.get('X-Response-Id');

    if (upstreamResponseId !== null && upstreamResponseId !== streamId) {
      await cleanupPendingStream();
      return errorResponse(
        { inferenceModel, responseId: upstreamResponseId },
        'agent_error',
        'Request failed',
      );
    }
    const responseId = streamId;

    const upstreamBody = upstream.body;

    if (upstreamBody === null) {
      await cleanupPendingStream();
      return errorResponse(
        { inferenceModel, responseId },
        'agent_error',
        'Empty stream from API',
      );
    }

    const meta = {
      inferenceModel,
      ...(regenerationReplacement !== null && {
        replacementMessageId: regenerationReplacement.messageId,
      }),
      responseId: streamId,
    };
    // Chosen here so the browser and the stored answer share one id; otherwise
    // regenerating an answer before reloading the page cannot find it.
    const assistantMessageId =
      regenerationReplacement?.messageId ?? crypto.randomUUID();

    const stream = createUIMessageStream<MyUIMessage>({
      execute: async ({ writer }) => {
        await translateToUiStream(parseProtocolV2(upstreamBody), writer, {
          ...meta,
          messageId: assistantMessageId,
        });
      },
      onEnd: async ({ responseMessage }) => {
        try {
          await persistAssistantMessage({
            assistantMessageId,
            chatState,
            conversationId,
            meta,
            regenerationReplacement,
            responseMessage,
            streamId,
            userId,
          });

          await clearChatActiveStream({
            chatState,
            conversationId,
            streamId,
            userId,
          });
        } finally {
          activeChatProducers.unregister(streamId);
        }
      },
      // Generic: this string reaches the browser, so don't leak raw errors.
      onError: () => 'stream error',
    });

    return createUIMessageStreamResponse({
      consumeSseStream: async ({ stream: sseStream }) => {
        await startResumableChatStream({
          chatState,
          conversationId,
          sseStream,
          streamId,
          upstreamController,
          userId,
          waitUntil: after,
        });
      },
      stream,
    });
  } catch (error) {
    return error instanceof AuthenticationRequiredError
      ? unauthenticated()
      : errorResponse({}, 'internal', 'Request failed');
  }
};
