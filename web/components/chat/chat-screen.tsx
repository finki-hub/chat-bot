'use client';

import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import type { Translate } from '@/lib/i18n';

import { Composer, type ComposerHandle } from '@/components/chat/composer';
import { ConversationContextBar } from '@/components/chat/conversation-context-bar';
import { ServiceBanner } from '@/components/chat/service-banner';
import { Thread } from '@/components/chat/thread';
import { useConversationSharing } from '@/components/chat/use-conversation-sharing';
import { CredentialSettingsDialog } from '@/components/shell/credential-settings-dialog';
import { Header } from '@/components/shell/header';
import { Sidebar } from '@/components/shell/sidebar';
import { DESKTOP_SIDEBAR_QUERY } from '@/components/shell/sidebar-helpers';
import { SidebarUserIdentity } from '@/components/shell/sidebar-user-identity';
import { analytics } from '@/lib/analytics';
import { isModelAvailable, recoverSelectedModel } from '@/lib/model-catalog';
import { isReasoningEnabledForModel } from '@/lib/reasoning';
import { DEFAULT_MODEL, useUiStore } from '@/lib/ui-store';
import { useConversationVisits } from '@/lib/use-conversation-visits';
import { useConversations } from '@/lib/use-conversations';
import { useCredentials } from '@/lib/use-credentials';
import { useDocumentTitle } from '@/lib/use-document-title';
import { useFollowUpSuggestions } from '@/lib/use-follow-up-suggestions';
import { useHealth } from '@/lib/use-health';
import { useT } from '@/lib/use-language';
import { useModels } from '@/lib/use-models';
import { useStartingConversation } from '@/lib/use-starting-conversation';
import { useStoredSettings } from '@/lib/use-stored-settings';

const useIsomorphicLayoutEffect =
  typeof window === 'undefined' ? useEffect : useLayoutEffect;

const noop = () => {};

const subscribeToMediaQuery = (
  media: MediaQueryList,
  onChange: (event: MediaQueryListEvent) => void,
) => {
  media.addEventListener('change', onChange);

  return () => {
    media.removeEventListener('change', onChange);
  };
};

// A pending value applies only while its own conversation is open.
const valueForConversation = <T extends { conversationId: string }>(
  value: null | T,
  activeId: null | string,
): T | undefined =>
  // eslint-disable-next-line @typescript-eslint/prefer-optional-chain -- sonarjs/different-types-comparison wrongly rejects the optional chain.
  value !== null && value.conversationId === activeId ? value : undefined;

const pageTitle = (
  t: Translate,
  activeId: null | string,
  conversationTitle: string,
) =>
  activeId === null
    ? t('app.pageTitle')
    : `${conversationTitle} · ${t('app.pageTitle')}`;

const useResumable = (
  conversations: ReadonlyArray<{ id: string; title: string }>,
  onSelect: (id: string) => void,
) => {
  const id = useUiStore((s) => s.resumableConversationId);
  const title = conversations.find(
    (conversation) => conversation.id === id,
  )?.title;

  return id === null || title === undefined
    ? undefined
    : {
        onResume: () => {
          analytics.capture('conversation_resumed');
          onSelect(id);
        },
        title,
      };
};

const ChatWorkspace = () => {
  const t = useT();

  const model = useUiStore((s) => s.model);
  const setModel = useUiStore((s) => s.setModel);
  const reasoning = useUiStore((s) => s.reasoning);
  const setReasoning = useUiStore((s) => s.setReasoning);
  const sidebarOpen = useUiStore((s) => s.sidebarOpen);
  const reasoningActive = isReasoningEnabledForModel(model, reasoning);
  const toggleSidebar = useUiStore((s) => s.toggleSidebar);
  const setSidebarOpen = useUiStore((s) => s.setSidebarOpen);
  const [sidebarSynced, setSidebarSynced] = useState(false);
  const [desktopSidebar, setDesktopSidebar] = useState(false);
  const [credentialSettingsOpen, setCredentialSettingsOpen] = useState(false);
  const [queuedQuestion, setQueuedQuestion] = useState<string>();
  const [pendingJump, setPendingJump] = useState<null | {
    conversationId: string;
    messageId: string;
  }>(null);
  const [selectedConversationTitle, setSelectedConversationTitle] =
    useState<null | {
      conversationId: string;
      title: string;
    }>(null);
  const credentialReturnFocusRef = useRef<HTMLElement | null>(null);
  const sidebarTriggerRef = useRef<HTMLButtonElement>(null);
  const composerRef = useRef<ComposerHandle>(null);

  const showCredentialSettings = useCallback(
    (returnFocusTarget: HTMLElement | null) => {
      credentialReturnFocusRef.current = returnFocusTarget;
      if (!desktopSidebar) {
        setSidebarOpen(false);
      }
      setCredentialSettingsOpen(true);
    },
    [desktopSidebar, setSidebarOpen],
  );
  const openCredentialSettings = useCallback(
    (returnFocusTarget: HTMLElement) => {
      showCredentialSettings(returnFocusTarget);
    },
    [showCredentialSettings],
  );
  const openCredentialSettingsFromAccount = useCallback(
    (accountTrigger: HTMLButtonElement | null = null) => {
      showCredentialSettings(
        desktopSidebar ? accountTrigger : sidebarTriggerRef.current,
      );
    },
    [desktopSidebar, showCredentialSettings],
  );
  const restoreCredentialSettingsFocus = useCallback(() => {
    const target = credentialReturnFocusRef.current;
    credentialReturnFocusRef.current = null;
    const connectedTarget =
      target?.isConnected === true ? target : sidebarTriggerRef.current;
    if (connectedTarget?.isConnected !== true) {
      return false;
    }
    connectedTarget.focus();
    return true;
  }, []);

  const { unavailable } = useHealth();

  useIsomorphicLayoutEffect(() => {
    if (typeof matchMedia !== 'function') {
      return noop;
    }

    const media = matchMedia(DESKTOP_SIDEBAR_QUERY);
    const syncSidebarWithViewport = (event: MediaQueryListEvent) => {
      setDesktopSidebar(event.matches);
      setSidebarOpen(event.matches);
    };

    setDesktopSidebar(media.matches);
    setSidebarOpen(media.matches);
    setSidebarSynced(true);

    return subscribeToMediaQuery(media, syncSidebarWithViewport);
  }, [setSidebarOpen]);

  const {
    isError: modelsError,
    isLoading: modelsLoading,
    models: modelList,
  } = useModels();
  const {
    credentials,
    isError: credentialsError,
    isLoading: credentialsLoading,
  } = useCredentials();
  const availableProviders = useMemo(
    () =>
      new Set<string>(
        credentials
          .filter((credential) => credential.has_api_key)
          .map((credential) => credential.provider),
      ),
    [credentials],
  );
  const availableModels = useMemo(
    () =>
      modelList.filter((entry) => isModelAvailable(entry, availableProviders)),
    [availableProviders, modelList],
  );
  const selectedModelAvailable = availableModels.some(
    (entry) => entry.id === model,
  );

  useEffect(() => {
    // The chosen model may need the user's own key, which can load later.
    const awaitingKey =
      credentialsLoading && modelList.some((entry) => entry.id === model);
    if (
      modelsLoading ||
      modelsError ||
      awaitingKey ||
      availableModels.length === 0
    ) {
      return;
    }
    const recovered = recoverSelectedModel(
      availableModels,
      model,
      DEFAULT_MODEL,
    );
    if (recovered !== model) {
      setModel(recovered);
    }
  }, [
    availableModels,
    credentialsLoading,
    model,
    modelList,
    modelsError,
    modelsLoading,
    setModel,
  ]);
  const {
    activeError,
    activeId,
    activeStatus,
    answerFailed,
    conversationListError,
    conversationListLoading,
    conversations,
    generatingTitleId,
    hydratingConversation,
    messages,
    onClearAll,
    onDelete,
    onEditMessage,
    onGenerateTitle,
    onNewChat,
    onPin,
    onRename,
    onRetryConversationList,
    onSelect,
    onStop,
    renderActions,
    retry,
    status,
    submitMessage,
  } = useConversations(model, unavailable, reasoningActive);
  const activeConversationTitle =
    conversations.find((conversation) => conversation.id === activeId)?.title ??
    valueForConversation(selectedConversationTitle, activeId)?.title ??
    t('conversation.untitled');
  useDocumentTitle({
    failed: answerFailed,
    status,
    title: pageTitle(t, activeId, activeConversationTitle),
  });
  const handleSelectConversation = useCallback(
    (id: string) => {
      setPendingJump(null);
      setSelectedConversationTitle(null);
      onSelect(id);
    },
    [onSelect],
  );
  const handleNewChat = useCallback(() => {
    setPendingJump(null);
    setSelectedConversationTitle(null);
    onNewChat();
  }, [onNewChat]);
  useConversationVisits({
    onNewChat: handleNewChat,
    onSelect: handleSelectConversation,
    status,
  });
  const resumable = useResumable(conversations, handleSelectConversation);
  const handleSelectSearchResult = useCallback(
    (
      conversationId: string,
      messageId: null | string,
      conversationTitle: null | string,
    ) => {
      setPendingJump(messageId === null ? null : { conversationId, messageId });
      setSelectedConversationTitle(
        conversationTitle === null
          ? null
          : { conversationId, title: conversationTitle },
      );
      onSelect(conversationId);
    },
    [onSelect],
  );
  const handleJumpHandled = useCallback(() => {
    setPendingJump(null);
  }, []);
  const jumpToMessageId = valueForConversation(
    pendingJump,
    activeId,
  )?.messageId;
  const { followUps, markStopped } = useFollowUpSuggestions({
    activeError,
    conversationId: activeId,
    messages,
    model,
    status,
  });
  const handleStop = useCallback(() => {
    markStopped();
    onStop();
  }, [markStopped, onStop]);
  // One share state for the header (phones) and the context bar (wider screens).
  const sharing = useConversationSharing(activeId);
  const exportDisabled = status === 'streaming' || status === 'submitted';

  return (
    <div className="flex h-dvh w-full flex-col">
      <Header
        conversation={
          activeId
            ? {
                exportDisabled,
                messages,
                sharing,
                title: activeConversationTitle,
              }
            : undefined
        }
        onNewChat={handleNewChat}
        onToggleSidebar={toggleSidebar}
        sidebarOpen={sidebarSynced && sidebarOpen}
        sidebarTriggerRef={sidebarTriggerRef}
      />
      <CredentialSettingsDialog
        onOpenChangeAction={setCredentialSettingsOpen}
        onRestoreFocusAction={restoreCredentialSettingsFocus}
        open={credentialSettingsOpen}
      />
      {unavailable ? <ServiceBanner /> : null}
      <div className="flex min-h-0 flex-1">
        <Sidebar
          activeId={activeId}
          conversations={conversations}
          footer={
            <SidebarUserIdentity
              hasConversations={conversations.length > 0}
              onClearAll={onClearAll}
              onOpenCredentialsAction={openCredentialSettingsFromAccount}
            />
          }
          generatingTitleId={generatingTitleId}
          listError={conversationListError}
          listLoading={conversationListLoading}
          mobile={!sidebarSynced || !desktopSidebar}
          onClose={() => {
            setSidebarOpen(false);
          }}
          onDelete={onDelete}
          onGenerateTitle={onGenerateTitle}
          onNewChat={handleNewChat}
          onOpen={() => {
            setSidebarOpen(true);
          }}
          onPin={onPin}
          onRename={onRename}
          onRetryList={onRetryConversationList}
          onSelect={handleSelectConversation}
          onSelectMessage={handleSelectSearchResult}
          open={sidebarSynced && sidebarOpen}
          synced={sidebarSynced}
        />
        <main
          className="flex min-w-0 flex-1 flex-col"
          id="main-content"
          tabIndex={-1}
        >
          {activeId ? (
            <ConversationContextBar
              conversationId={activeId}
              exportDisabled={exportDisabled}
              messages={messages}
              sharing={sharing}
              title={activeConversationTitle}
            />
          ) : null}
          <Thread
            activeError={activeError}
            activeStatus={activeStatus}
            conversationId={activeId}
            followUps={followUps}
            hydrating={hydratingConversation}
            jumpToMessageId={jumpToMessageId}
            messages={messages}
            onEditMessage={
              unavailable || !selectedModelAvailable ? undefined : onEditMessage
            }
            onJumpHandled={handleJumpHandled}
            onManageCredentials={openCredentialSettings}
            onPickSuggestion={
              // Suggestions bypass the composer's send gate, so hide them until the selected model is usable.
              unavailable || !selectedModelAvailable
                ? undefined
                : async (text) => {
                    setQueuedQuestion(undefined);
                    return submitMessage(text);
                  }
            }
            onRetry={unavailable ? undefined : retry}
            onStartQuestion={(opening) => {
              composerRef.current?.startQuestion(opening);
            }}
            queuedQuestion={queuedQuestion}
            renderActions={renderActions}
            resumable={resumable}
            retryPending={
              hydratingConversation && activeError?.code === 'history_load'
            }
            status={status}
          />
          <Composer
            answerFailed={answerFailed}
            availableProviders={availableProviders}
            conversationId={activeId}
            credentialsError={credentialsError}
            credentialsLoading={credentialsLoading}
            disabled={unavailable}
            handleRef={composerRef}
            model={model}
            models={modelList}
            modelsError={modelsError}
            modelsLoading={modelsLoading}
            onModelChange={setModel}
            onReasoningChange={setReasoning}
            onStop={handleStop}
            onSubmit={async (text, queued) => {
              setQueuedQuestion(queued ? text : undefined);
              return submitMessage(text);
            }}
            reasoning={reasoningActive}
            showDisclaimer={messages.length === 0}
            status={status}
          />
        </main>
      </div>
    </div>
  );
};

// Part of the server's HTML, so a slow connection does not start with a blank
// page. It takes no taps until the chat replaces it.
const ChatPlaceholder = () => (
  <div
    className="flex h-dvh w-full flex-col"
    data-testid="chat-placeholder"
    inert
  >
    <Header onToggleSidebar={() => undefined} />
  </div>
);

const StartedChat = () =>
  useStartingConversation() ? <ChatWorkspace /> : <ChatPlaceholder />;

export const ChatScreen = () =>
  useStoredSettings() ? <StartedChat /> : <ChatPlaceholder />;
