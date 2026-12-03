'use client';

import { posthog } from 'posthog-js';
import { useCallback, useMemo, useRef } from 'react';

import type { FeedbackSelection, MyUIMessage } from '@/lib/api-types';

import { fireAndForget } from '@/lib/async';
import { renderAnswerActions } from '@/lib/conversation-actions';
import {
  applyFeedback,
  previewRegeneration,
} from '@/lib/conversation-message-state';
import { t } from '@/lib/i18n';
import { useUiStore } from '@/lib/ui-store';
import { useConversationChatRuntime } from '@/lib/use-conversation-chat-runtime';
import { useConversationList } from '@/lib/use-conversation-list';
import { useConversationManagement } from '@/lib/use-conversation-management';
import { useGeneratedTitle } from '@/lib/use-generated-title';
import { useStopChat } from '@/lib/use-stop-chat';

export const useConversations = (
  model: string,
  disabled = false,
  reasoning = false,
) => {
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
    [conversations, pendingTitleId],
  );
  const handleStop = useStopChat({ activeRequest, convoIdRef, model, stop });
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

  const lastNonEmptyMessagesRef = useRef<readonly MyUIMessage[]>([]);
  const previewMessages = previewRegeneration(messages, regeneratingMessageId);
  if (previewMessages.length > 0) {
    lastNonEmptyMessagesRef.current = previewMessages;
  }
  const visibleMessages =
    hydratingConversation &&
    previewMessages.length === 0 &&
    activeError?.code !== 'history_load'
      ? [...lastNonEmptyMessagesRef.current]
      : previewMessages;
  const renderActions = renderAnswerActions({
    disabled,
    messages: visibleMessages,
    onVote: recordFeedback,
    regenerate: regenerateMessage,
    status,
  });

  return {
    activeError,
    activeId,
    activeStatus,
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
          posthog.capture('question_edited', {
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
