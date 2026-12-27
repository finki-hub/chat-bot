'use client';

import { useCallback, useMemo, useRef, useState } from 'react';

import type { FeedbackSelection, MyUIMessage } from '@/lib/api-types';

import { analytics } from '@/lib/analytics';
import { fireAndForget } from '@/lib/async';
import { renderAnswerActions } from '@/lib/conversation-actions';
import {
  applyFeedback,
  previewRegeneration,
} from '@/lib/conversation-message-state';
import { useUiStore } from '@/lib/ui-store';
import { useAnswerStopped } from '@/lib/use-answer-stopped';
import { useConversationChatRuntime } from '@/lib/use-conversation-chat-runtime';
import { useConversationList } from '@/lib/use-conversation-list';
import { useConversationManagement } from '@/lib/use-conversation-management';
import { useGeneratedTitle } from '@/lib/use-generated-title';
import { useT } from '@/lib/use-language';
import { useStopChat } from '@/lib/use-stop-chat';

const sameMessages = (
  a: readonly MyUIMessage[],
  b: readonly MyUIMessage[],
): boolean =>
  a.length === b.length && a.every((message, index) => message === b[index]);

export const useConversations = (
  model: string,
  disabled = false,
  reasoning = false,
) => {
  const t = useT();

  const activeId = useUiStore((s) => s.activeConversationId);
  const setActiveId = useUiStore((s) => s.setActiveConversationId);
  const preserveEmptyHydrationIdRef = useRef<null | string>(null);

  const {
    conversations,
    error: conversationListError,
    loading: conversationListLoading,
    refreshConversations,
  } = useConversationList();
  const {
    activeError,
    activeRequest,
    activeStatus,
    convoIdRef,
    editMessage,
    hydratingConversation,
    messages,
    modelRef,
    regenerate,
    regeneratedOriginalRef,
    regeneratingMessageId,
    regeneratingMessageIdRef,
    retryHydration,
    sendMessageRef,
    setActiveError,
    setActiveStatus,
    setMessages,
    setRegeneratingMessageId,
    status,
    stop,
  } = useConversationChatRuntime({
    activeId,
    model,
    preserveEmptyHydrationIdRef,
    reasoning,
    refreshConversations,
    setActiveId,
  });
  const {
    generatingTitleId,
    handleGenerateTitle,
    pendingTitleId,
    titleNewChat,
  } = useGeneratedTitle({ conversations, modelRef, refreshConversations });
  const shownConversations = useMemo(
    () =>
      pendingTitleId === null
        ? conversations
        : conversations.map((conversation) =>
            conversation.id === pendingTitleId
              ? { ...conversation, title: t('sidebar.new'), titlePending: true }
              : conversation,
          ),
    [conversations, pendingTitleId, t],
  );
  const stopChat = useStopChat({ activeRequest, convoIdRef, model, stop });
  const [answerStopped, markStopped] = useAnswerStopped(activeId, status);
  const handleStop = useCallback<typeof stopChat>(
    (trigger, order) => {
      markStopped();
      return stopChat(trigger, order);
    },
    [markStopped, stopChat],
  );
  const {
    handleClearAll,
    handleDelete,
    handleNewChat,
    handlePin,
    handleRename,
    handleSelect,
    submitMessage,
  } = useConversationManagement({
    convoIdRef,
    handleStop,
    model,
    preserveEmptyHydrationIdRef,
    refreshConversations,
    sendMessageRef,
    setActiveError,
    setActiveId,
    setMessages,
    status,
    titleNewChat,
  });

  const retry = useCallback(() => {
    if (disabled) {
      return;
    }
    if (activeError?.code === 'history_load') {
      retryHydration();
      return;
    }
    setActiveError(undefined);
    fireAndForget(regenerate());
  }, [activeError?.code, disabled, regenerate, retryHydration, setActiveError]);

  const regenerateMessage = useCallback(
    (options: { messageId: string }) => {
      if (disabled) {
        return;
      }
      regeneratingMessageIdRef.current = options.messageId;
      const original = messages.find(
        (message) => message.id === options.messageId,
      );
      regeneratedOriginalRef.current =
        original === undefined
          ? null
          : { conversationId: convoIdRef.current, message: original };
      setRegeneratingMessageId(options.messageId);
      void regenerate(options);
      setActiveError(undefined);
      setActiveStatus(undefined);
    },
    [
      convoIdRef,
      disabled,
      messages,
      regenerate,
      regeneratedOriginalRef,
      regeneratingMessageIdRef,
      setActiveError,
      setActiveStatus,
      setRegeneratingMessageId,
    ],
  );

  const recordFeedback = useCallback(
    (messageId: string, vote: FeedbackSelection) => {
      setMessages(applyFeedback(messageId, vote));
    },
    [setMessages],
  );

  const previewMessages = useMemo(
    () => previewRegeneration(messages, regeneratingMessageId),
    [messages, regeneratingMessageId],
  );
  // Kept on screen while the next conversation's history loads.
  const [lastNonEmptyMessages, setLastNonEmptyMessages] = useState<
    readonly MyUIMessage[]
  >([]);
  if (
    previewMessages.length > 0 &&
    !sameMessages(previewMessages, lastNonEmptyMessages)
  ) {
    setLastNonEmptyMessages(previewMessages);
  } else if (
    activeId === null &&
    previewMessages.length === 0 &&
    lastNonEmptyMessages.length > 0
  ) {
    // Past a new chat, they would belong to neither conversation.
    setLastNonEmptyMessages([]);
  }
  const keepLastMessages =
    hydratingConversation &&
    previewMessages.length === 0 &&
    activeError?.code !== 'history_load';
  const visibleMessages = useMemo(
    () => (keepLastMessages ? [...lastNonEmptyMessages] : previewMessages),
    [keepLastMessages, lastNonEmptyMessages, previewMessages],
  );
  const renderActions = useCallback(
    (message: MyUIMessage) =>
      renderAnswerActions({
        disabled,
        messages: visibleMessages,
        onVote: recordFeedback,
        regenerate: regenerateMessage,
        status,
      })(message),
    [disabled, visibleMessages, recordFeedback, regenerateMessage, status],
  );

  return {
    activeError,
    activeId,
    activeStatus,
    answerFailed: activeError !== undefined || answerStopped,
    conversationListError,
    conversationListLoading,
    conversations: shownConversations,
    generatingTitleId,
    hydratingConversation,
    messages: visibleMessages,
    onClearAll: handleClearAll,
    onDelete: handleDelete,
    onEditMessage: disabled
      ? undefined
      : (messageId: string, text: string) => {
          setActiveError(undefined);
          /* eslint-disable camelcase -- PostHog event properties are snake_case. */
          analytics.capture('question_edited', {
            message_count: visibleMessages.length,
            message_index: visibleMessages.findIndex(
              (message) => message.id === messageId,
            ),
          });
          /* eslint-enable camelcase -- end of PostHog snake_case properties. */
          fireAndForget(editMessage(messageId, text));
        },
    onGenerateTitle: handleGenerateTitle,
    onNewChat: handleNewChat,
    onPin: handlePin,
    onRename: handleRename,
    onRetryConversationList: refreshConversations,
    onSelect: handleSelect,
    onStop: () => {
      fireAndForget(handleStop('user'));
    },
    renderActions,
    retry,
    status,
    submitMessage,
  };
};
