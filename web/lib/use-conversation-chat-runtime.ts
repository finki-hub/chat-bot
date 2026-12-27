'use client';

import { useChat } from '@ai-sdk/react';
import { type RefObject, useEffect, useMemo, useRef, useState } from 'react';

import type { ErrorNotice, MyUIMessage, StatusPart } from '@/lib/api-types';

import { ActiveChatRequest } from '@/lib/active-chat-request';
import { fireAndForget } from '@/lib/async';
import {
  finalizeMessage,
  replaceFinishedMessage,
  restoreRegeneratedOriginal,
} from '@/lib/conversation-message-state';
import { hasText } from '@/lib/message-parts';
import { isSponsoredModel } from '@/lib/model-catalog';
import { AnswerNoLongerStreamingError } from '@/lib/resume-dropped-stream';
import {
  buildChatTransport,
  loadChatConversationHistory,
} from '@/lib/transport';
import { useConversationHydration } from '@/lib/use-conversation-hydration';
import { useT } from '@/lib/use-language';
import { useModels } from '@/lib/use-models';
import { useStreamTiming } from '@/lib/use-stream-timing';

type UseConversationChatRuntimeOptions = {
  readonly activeId: null | string;
  readonly model: string;
  readonly preserveEmptyHydrationIdRef: RefObject<null | string>;
  readonly reasoning: boolean;
  readonly refreshConversations: () => Promise<void>;
  readonly setActiveId: (id: null | string) => void;
};

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isOptionalString = (value: unknown): value is string | undefined =>
  value === undefined || typeof value === 'string';

const isErrorNotice = (value: unknown): value is ErrorNotice =>
  isRecord(value) &&
  typeof value['code'] === 'string' &&
  typeof value['message'] === 'string' &&
  isOptionalString(value['resets_at']);

const isStatusPart = (value: unknown): value is StatusPart =>
  isRecord(value) &&
  typeof value['label'] === 'string' &&
  isOptionalString(value['stage']) &&
  isOptionalString(value['tool']);

// The SDK's resume probe for a fresh chat id answers 204 and resets `status`
// to 'ready' while the real request is still in flight, which hid every
// pending indicator (and re-offered Send) until the first content chunk.
const useInFlightStatus = <S extends string>(
  activeRequest: ActiveChatRequest,
  status: S,
) => {
  // Each run gets its own token, so a stopped run settling late cannot clear
  // the flag of the run that replaced it.
  const runCounterRef = useRef(0);
  const [inFlight, setInFlight] = useState<null | {
    readonly id: number;
    readonly request: ActiveChatRequest;
  }>(null);
  const run: ActiveChatRequest['run'] = async (operation) => {
    runCounterRef.current += 1;
    const id = runCounterRef.current;
    setInFlight({ id, request: activeRequest });
    try {
      return await activeRequest.run(operation);
    } finally {
      setInFlight((current) => (current?.id === id ? null : current));
    }
  };
  const effectiveStatus: 'submitted' | S =
    status === 'ready' && inFlight?.request === activeRequest
      ? 'submitted'
      : status;

  return { effectiveStatus, run };
};

// The saved conversation, once it ends with this answer.
const loadSavedAnswer = async (
  id: string,
  responseId: string,
): Promise<MyUIMessage[] | null> => {
  try {
    const history = await loadChatConversationHistory(id);
    return history?.messages.at(-1)?.metadata?.responseId === responseId
      ? [...history.messages]
      : null;
  } catch {
    return null;
  }
};

export const useConversationChatRuntime = ({
  activeId,
  model,
  preserveEmptyHydrationIdRef,
  reasoning,
  refreshConversations,
  setActiveId,
}: UseConversationChatRuntimeOptions) => {
  const t = useT();

  const [activeStatus, setActiveStatus] = useState<StatusPart | undefined>();
  const [activeError, setActiveError] = useState<ErrorNotice | undefined>();
  const convoIdRef = useRef<null | string>(activeId);
  const startedAtRef = useRef<null | number>(null);
  const firstTokenAtRef = useRef<null | number>(null);
  const activeErrorRef = useRef<ErrorNotice | undefined>(undefined);
  const regeneratingMessageIdRef = useRef<null | string>(null);
  // The answer being regenerated, put back if the user stops before new text.
  // A stop can settle after a switch, so it is restored only in its own conversation.
  const regeneratedOriginalRef = useRef<null | {
    readonly conversationId: null | string;
    readonly message: MyUIMessage;
  }>(null);
  const [regeneratingMessageId, setRegeneratingMessageId] = useState<
    null | string
  >(null);
  const { models, refetch: refetchModels } = useModels();
  const refetchModelsRef = useRef(refetchModels);
  refetchModelsRef.current = refetchModels;
  const sponsoredModelRef = useRef(false);
  sponsoredModelRef.current = models.some(
    (entry) => entry.id === model && isSponsoredModel(entry),
  );
  const sponsoredRefreshHandledRef = useRef(false);

  const refreshSponsoredModels = () => {
    if (!sponsoredModelRef.current || sponsoredRefreshHandledRef.current) {
      return;
    }
    sponsoredRefreshHandledRef.current = true;
    fireAndForget(refetchModelsRef.current());
  };

  const modelRef = useRef(model);
  modelRef.current = model;
  const reasoningRef = useRef(reasoning);
  reasoningRef.current = reasoning;
  const activeRequest = useMemo(
    () => new ActiveChatRequest(activeId),
    [activeId],
  );
  const transport = useMemo(
    () =>
      activeRequest.transport(
        buildChatTransport(() => ({
          model: modelRef.current,
          reasoning: reasoningRef.current,
        })),
      ),
    [activeRequest],
  );

  const showNetworkError = () => {
    setActiveError(
      (prev) => prev ?? { code: 'network', message: t('error.description') },
    );
  };

  const {
    clearError,
    messages,
    regenerate,
    sendMessage,
    setMessages,
    status,
    stop,
  } = useChat<MyUIMessage>({
    id: activeId ?? undefined,
    onData: (part) => {
      switch (part.type) {
        case 'data-error':
          if (isErrorNotice(part.data)) {
            setActiveError(part.data);
            activeErrorRef.current = part.data;
          }
          break;

        case 'data-reset':
          setActiveStatus(undefined);
          break;

        case 'data-status':
          if (isStatusPart(part.data)) {
            setActiveStatus(part.data);
          }
          break;

        default:
          break;
      }
    },
    onError: (error) => {
      refreshSponsoredModels();
      regeneratingMessageIdRef.current = null;
      setRegeneratingMessageId(null);
      // The answer finished while the connection was down, so it is loaded.
      const loadFinishedAnswer = async (
        id: string,
        responseId: string,
      ): Promise<void> => {
        const saved = await loadSavedAnswer(id, responseId);
        // The user may have moved on in the meantime.
        if (convoIdRef.current !== id || activeRequest.isActive) {
          return;
        }
        if (saved === null) {
          showNetworkError();
          return;
        }
        setMessages(saved);
        clearError();
        fireAndForget(refreshConversations());
      };
      if (
        activeId !== null &&
        error instanceof AnswerNoLongerStreamingError &&
        error.responseId !== undefined
      ) {
        fireAndForget(loadFinishedAnswer(activeId, error.responseId));
        return;
      }
      showNetworkError();
    },
    onFinish: ({ isAbort, isError, message }) => {
      if (!isAbort) {
        refreshSponsoredModels();
      }
      const finishedConversationId = activeId;
      setActiveStatus(undefined);
      const replacementId =
        regeneratingMessageIdRef.current ??
        message.metadata?.replacementMessageId ??
        null;
      const error = activeErrorRef.current;
      activeErrorRef.current = undefined;
      const original = regeneratedOriginalRef.current;
      regeneratedOriginalRef.current = null;
      if (
        isAbort &&
        original?.conversationId === convoIdRef.current &&
        !hasText(message)
      ) {
        setMessages(restoreRegeneratedOriginal(original.message));
      }
      if (isAbort || isError) {
        regeneratingMessageIdRef.current = null;
        setRegeneratingMessageId(null);
        return;
      }
      if (finishedConversationId === null) {
        return;
      }
      regeneratingMessageIdRef.current = null;
      setRegeneratingMessageId(null);
      const finalizedBase = finalizeMessage(
        message,
        startedAtRef.current,
        firstTokenAtRef.current,
      );
      const withError =
        error === undefined
          ? finalizedBase
          : {
              ...finalizedBase,
              metadata: { ...finalizedBase.metadata, error },
            };
      const finalized =
        replacementId === null
          ? withError
          : { ...withError, id: replacementId };
      setMessages((prev) => {
        const next = replaceFinishedMessage({
          pruneAfterReplacement: replacementId !== null,
          replacement: finalized,
          streamMessageId: message.id,
        })(prev);
        fireAndForget(refreshConversations());
        return next;
      });
    },
    resume: activeId !== null,
    transport,
  });
  useEffect(() => {
    if (status === 'submitted' || status === 'streaming') {
      sponsoredRefreshHandledRef.current = false;
    }
  }, [status]);
  const activeStreamConversationIdRef = useRef<null | string>(null);
  if (activeId !== null && status !== 'ready') {
    activeStreamConversationIdRef.current = activeId;
  }
  const { effectiveStatus, run } = useInFlightStatus(activeRequest, status);
  const sendCurrentMessage: typeof sendMessage = (message, options) =>
    run((metadata) => sendMessage(message, { ...options, metadata }));
  const regenerateCurrentMessage: typeof regenerate = (options) =>
    run((metadata) => regenerate({ ...options, metadata }));
  const sendMessageRef = useRef(sendCurrentMessage);
  sendMessageRef.current = sendCurrentMessage;
  // Resends an earlier question with new text; the SDK drops what followed it.
  const editMessage = (messageId: string, text: string) =>
    run((metadata) => sendMessage({ messageId, text }, { metadata }));

  useStreamTiming({
    firstTokenAtRef,
    messages,
    startedAtRef,
    status,
  });

  const { hydratingConversation, retryHydration } = useConversationHydration({
    activeId,
    activeStreamConversationIdRef,
    convoIdRef,
    preserveEmptyHydrationIdRef,
    setActiveError,
    setActiveId,
    setActiveStatus,
    setMessages,
  });

  return {
    activeError,
    activeRequest,
    activeStatus,
    convoIdRef,
    editMessage,
    hydratingConversation,
    messages,
    modelRef,
    regenerate: regenerateCurrentMessage,
    regeneratedOriginalRef,
    regeneratingMessageId,
    regeneratingMessageIdRef,
    retryHydration,
    sendMessageRef,
    setActiveError,
    setActiveStatus,
    setMessages,
    setRegeneratingMessageId,
    status: effectiveStatus,
    stop,
  };
};
