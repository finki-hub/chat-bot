import {
  BriefcaseBusiness,
  CreditCard,
  DoorOpen,
  GraduationCap,
  History,
  Users,
  Video,
} from 'lucide-react';
import { type ReactNode, useEffect, useRef, useState } from 'react';

import type { ErrorNotice, MyUIMessage, StatusPart } from '@/lib/api-types';
import type { FollowUps } from '@/lib/use-follow-up-suggestions';

import {
  Conversation,
  ConversationContent,
  ConversationScrollButton,
  ScrollToNewQuestion,
} from '@/components/ai-elements/conversation';
import { Message, MessageContent } from '@/components/ai-elements/message';
import { ActivityLine } from '@/components/chat/activity-line';
import { FollowUpSuggestions } from '@/components/chat/follow-up-suggestions';
import { AssistantMessage, MessageError } from '@/components/chat/message';
import { UserMessage } from '@/components/chat/user-message';
import {
  hasReasoning,
  hasText,
  hasToolCalls,
  lastText,
} from '@/lib/message-parts';
import { coursesShownBefore } from '@/lib/shown-courses';
import { STARTER_TOPICS, starterQuestions } from '@/lib/starter-questions';
import { useT } from '@/lib/use-language';
import { useNow } from '@/lib/use-today';

// The question the assistant message at `index` answers.
const questionBefore = (
  messages: readonly MyUIMessage[],
  index: number,
): string | undefined => {
  const previous = messages[index - 1];

  return previous?.role === 'user'
    ? (lastText(previous) ?? undefined)
    : undefined;
};

export type ThreadProps = {
  activeError?: ErrorNotice;
  activeStatus?: StatusPart;
  conversationId?: null | string;
  // Shown under the last answer while nothing streams.
  followUps?: FollowUps | null;
  hydrating?: boolean;
  jumpToMessageId?: string;
  messages: MyUIMessage[];
  // Edit-and-resend for sent questions; offered only while nothing streams.
  onEditMessage?: (messageId: string, text: string) => void;
  onJumpHandled?: () => void;
  onManageCredentials?: (returnFocusTarget: HTMLElement) => void;
  onPickSuggestion?: (text: string) => unknown;
  onRetry?: () => void;
  // The last question that waited for an answer to finish before it was sent.
  queuedQuestion?: string;
  renderActions?: (message: MyUIMessage) => ReactNode;
  // The conversation left before a long break, offered on the welcome screen.
  resumable?: ResumableConversation;
  retryPending?: boolean;
  status: 'error' | 'ready' | 'streaming' | 'submitted';
};

type ResumableConversation = {
  readonly onResume: () => void;
  readonly title: string;
};

const NON_BREAKING_SPACE = '\u{A0}';
const JUMP_TIMEOUT_MS = 2_000;

const CHIP =
  'group rounded-xl border border-border bg-card/60 px-4 py-3 text-left text-pretty text-sm text-foreground/90 shadow-sm transition-[background-color,border-color,box-shadow,transform] duration-200 hover:-translate-y-0.5 hover:border-primary/40 hover:bg-card hover:shadow-md focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring';
const TOPIC_ICONS = {
  consultations: Users,
  internships: BriefcaseBusiness,
  payments: CreditCard,
  recordings: Video,
  rooms: DoorOpen,
  theses: GraduationCap,
} as const;
const MESSAGE_ENTRANCE =
  'motion-safe:animate-in motion-safe:fade-in-0 motion-safe:slide-in-from-bottom-2 motion-safe:duration-500';

// One tap asks a ready question about something the chat can look up. On phones
// the topics slide in one row, so they fit above the composer.
const StarterTopics = ({ onPick }: { onPick: (text: string) => void }) => {
  const t = useT();

  return (
    <div className="flex w-full flex-col items-center gap-2.5">
      <p
        className="text-sm text-muted-foreground"
        id="starter-topics"
      >
        {t('thread.topics')}
      </p>
      <ul
        aria-labelledby="starter-topics"
        className="flex max-w-full gap-2 flex-wrap justify-center max-sm:pointer-coarse:w-full max-sm:pointer-coarse:flex-nowrap max-sm:pointer-coarse:justify-start max-sm:pointer-coarse:overflow-x-auto max-sm:pointer-coarse:p-1 max-sm:pointer-coarse:[scrollbar-width:none]"
      >
        {STARTER_TOPICS.map(({ key, ...topic }) => {
          const label = t(topic.label);
          const question = t(topic.question);
          const Icon = TOPIC_ICONS[key];

          return (
            <li key={key}>
              <button
                aria-label={`${label}: ${question}`}
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border border-border px-3 py-1.5 text-sm text-foreground/80 transition-colors hover:border-primary/40 hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring pointer-coarse:min-h-11"
                onClick={() => {
                  onPick(question);
                }}
                title={question}
                type="button"
              >
                <Icon
                  aria-hidden="true"
                  className="size-4 shrink-0 text-muted-foreground"
                />
                {label}
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
};

// Appears as one short fade, suggestions included, so a fresh load is never
// briefly blank or half-built.
const Welcome = ({
  onPick,
  resumable,
}: {
  onPick?: (text: string) => void;
  resumable?: ResumableConversation;
}) => {
  const t = useT();

  // Until the browser's date is known, hidden questions keep the place.
  const now = useNow();

  return (
    <div className="mx-auto flex w-full max-w-2xl flex-1 flex-col items-center justify-center gap-6 py-12 text-center max-sm:gap-4 max-sm:py-4 motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-200 [@media(max-height:500px)]:justify-start [@media(max-height:500px)]:gap-3 [@media(max-height:500px)]:py-3">
      <img
        alt={t('app.title')}
        className="h-16 w-16 object-contain max-sm:h-12 max-sm:w-12 drop-shadow-sm [@media(max-height:500px)]:h-12 [@media(max-height:500px)]:w-12"
        height={64}
        src="/logo.png"
        width={64}
      />
      <div className="space-y-2">
        <h2 className="text-2xl font-bold tracking-tight">
          {t('thread.emptyTitle')}
        </h2>
        <p className="text-muted-foreground">{t('thread.emptyDescription')}</p>
      </div>
      {onPick ? (
        <div
          className={`grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2 ${now === null ? 'invisible' : ''}`}
        >
          {starterQuestions(now?.slice(0, 10) ?? '')
            .map(t)
            .map((s) => (
              <button
                aria-label={s.replaceAll(NON_BREAKING_SPACE, ' ')}
                className={CHIP}
                key={s}
                onClick={() => {
                  onPick(s.replaceAll(NON_BREAKING_SPACE, ' '));
                }}
                type="button"
              >
                {s}
              </button>
            ))}
        </div>
      ) : null}
      {resumable ? (
        <button
          className="inline-flex min-h-11 max-w-full items-center gap-2 rounded-xl px-3 text-sm text-muted-foreground transition-colors hover:bg-muted hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          onClick={resumable.onResume}
          type="button"
        >
          <History
            aria-hidden="true"
            className="size-4 shrink-0"
          />
          <span className="truncate">
            {t('thread.resume')}: {resumable.title}
          </span>
        </button>
      ) : null}
      {onPick ? <StarterTopics onPick={onPick} /> : null}
    </div>
  );
};

type ThreadEmptyStateProps = Pick<
  ThreadProps,
  | 'activeError'
  | 'hydrating'
  | 'onManageCredentials'
  | 'onPickSuggestion'
  | 'onRetry'
  | 'resumable'
  | 'retryPending'
>;

// An opened conversation whose messages are on their way: the outline of a
// question and its answer, held back so a quick load shows nothing in between.
const LoadingConversation = () => {
  const t = useT();

  return (
    <output
      className="mx-auto flex w-full max-w-3xl flex-col gap-6 animate-in fade-in-0 fill-mode-backwards delay-200 duration-300 motion-reduce:duration-1"
      data-testid="conversation-loading"
    >
      <span className="sr-only">{t('thread.loading')}</span>
      <span className="h-10 w-3/5 self-end rounded-2xl bg-muted motion-safe:animate-pulse" />
      <span className="flex flex-col gap-3 motion-safe:animate-pulse">
        <span className="h-4 w-11/12 rounded bg-muted" />
        <span className="h-4 w-full rounded bg-muted" />
        <span className="h-4 w-2/3 rounded bg-muted" />
      </span>
    </output>
  );
};

const ThreadEmptyState = ({
  activeError,
  hydrating = false,
  onManageCredentials,
  onPickSuggestion,
  onRetry,
  resumable,
  retryPending,
}: ThreadEmptyStateProps) => {
  if (activeError === undefined) {
    return hydrating ? (
      <LoadingConversation />
    ) : (
      <Welcome
        onPick={onPickSuggestion}
        resumable={resumable}
      />
    );
  }

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-1 items-center px-4 py-8 sm:px-6">
      <div className="w-full">
        <MessageError
          errorPart={activeError}
          onManageCredentials={onManageCredentials}
          onRetry={onRetry}
          retryPending={retryPending}
        />
      </div>
    </div>
  );
};

const isBlank = (message: MyUIMessage): boolean =>
  !hasText(message) && !hasReasoning(message) && !hasToolCalls(message);

// A stopped or failed request can leave the last question without an answer,
// also after a reload, since an answer with no text is not stored.
const isUnanswered = (lastMessage: MyUIMessage | undefined): boolean =>
  lastMessage?.role === 'user' ||
  (lastMessage?.role === 'assistant' &&
    lastMessage.metadata?.error === undefined &&
    !hasText(lastMessage));

const lastAnswerState = ({
  activeError,
  activeStatus,
  hydrating,
  lastMessage,
  streaming,
}: {
  activeError: ErrorNotice | undefined;
  activeStatus: StatusPart | undefined;
  hydrating: boolean;
  lastMessage: MyUIMessage | undefined;
  streaming: boolean;
}) => {
  // The SDK can report ready while a status still shows work in progress.
  const unanswered =
    !streaming &&
    !hydrating &&
    !activeError &&
    activeStatus === undefined &&
    isUnanswered(lastMessage);

  return {
    // The last answer has nothing to show yet, or was stopped before it had any.
    hideBlankLastAnswer:
      (streaming && activeStatus === undefined) || unanswered,
    unanswered,
  };
};

const UnansweredNotice = ({ onRetry }: { onRetry?: () => void }) => {
  const t = useT();

  return (
    <output
      className="flex flex-col gap-2 rounded-md border border-border bg-muted/40 p-3 text-sm"
      data-testid="unanswered-notice"
    >
      <p className="text-muted-foreground">{t('thread.unanswered')}</p>
      {onRetry ? (
        <button
          className="self-start rounded-md border border-border px-3 py-1 text-sm hover:bg-muted focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
          onClick={onRetry}
          type="button"
        >
          {t('error.retry')}
        </button>
      ) : null}
    </output>
  );
};

// Remount the scroll container when another conversation, or the welcome screen, shows.
const conversationKey = (
  messages: readonly MyUIMessage[],
  conversationId: null | string | undefined,
): string =>
  `${messages.at(0)?.id ?? conversationId ?? 'unscoped'}:${messages.length === 0 ? 'welcome' : 'messages'}`;

const isAwaitingReply = ({
  activeStatus,
  lastMessage,
  streaming,
}: {
  activeStatus: unknown;
  lastMessage: MyUIMessage | undefined;
  streaming: boolean;
}): boolean =>
  streaming &&
  (lastMessage?.role !== 'assistant' ||
    (activeStatus === undefined && isBlank(lastMessage)));

export const Thread = ({
  activeError,
  activeStatus,
  conversationId,
  followUps,
  hydrating = false,
  jumpToMessageId,
  messages,
  onEditMessage,
  onJumpHandled,
  onManageCredentials,
  onPickSuggestion,
  onRetry,
  queuedQuestion,
  renderActions,
  resumable,
  retryPending,
  status,
}: ThreadProps) => {
  const t = useT();

  const [highlightedId, setHighlightedId] = useState<null | string>(null);
  const jumpStartRef = useRef<null | {
    messages: readonly MyUIMessage[];
    startedAt: number;
    target: string;
  }>(null);
  const lastAssistantId = messages.findLast((m) => m.role === 'assistant')?.id;
  const streaming = status === 'streaming' || status === 'submitted';
  const lastMessage = messages.at(-1);
  const shownCourses = coursesShownBefore(messages);
  const lastQuestion = messages.findLast((m) => m.role === 'user');
  const editQuestion = streaming ? undefined : onEditMessage;
  const settledLastMessageId = streaming ? undefined : lastMessage?.id;
  const awaitingReply = isAwaitingReply({
    activeStatus,
    lastMessage,
    streaming,
  });
  const { hideBlankLastAnswer, unanswered } = lastAnswerState({
    activeError,
    activeStatus,
    hydrating,
    lastMessage,
    streaming,
  });

  useEffect(() => {
    if (jumpToMessageId === undefined) {
      jumpStartRef.current = null;
      return () => {};
    }
    if (jumpStartRef.current?.target !== jumpToMessageId) {
      jumpStartRef.current = {
        messages,
        startedAt: Date.now(),
        target: jumpToMessageId,
      };
    }
    if (hydrating) {
      return () => {};
    }
    const element = document.querySelector<HTMLElement>(
      `[data-message-id="${CSS.escape(jumpToMessageId)}"]`,
    );
    if (element === null) {
      // Right after a switch, the previous conversation can still be loaded,
      // so give up only once different messages arrive or the wait times out.
      const start = jumpStartRef.current;
      const remaining = JUMP_TIMEOUT_MS - (Date.now() - start.startedAt);
      if (messages.length > 0 && messages !== start.messages) {
        onJumpHandled?.();
        return () => {};
      }
      const timeout = setTimeout(
        () => {
          onJumpHandled?.();
        },
        Math.max(remaining, 0),
      );
      return () => {
        clearTimeout(timeout);
      };
    }

    const timer = setTimeout(() => {
      element.scrollIntoView({ block: 'center' });
      element.focus({ preventScroll: true });
      setHighlightedId(jumpToMessageId);
      onJumpHandled?.();
    }, 0);

    return () => {
      clearTimeout(timer);
    };
  }, [hydrating, jumpToMessageId, messages, onJumpHandled]);

  useEffect(() => {
    if (highlightedId === null) {
      return () => {};
    }
    const timer = setTimeout(() => {
      setHighlightedId(null);
    }, 2_000);

    return () => {
      clearTimeout(timer);
    };
  }, [highlightedId]);

  const messageAnchorClass = (id: string): string =>
    highlightedId === id
      ? 'rounded-xl outline-none ring-2 ring-primary/50 ring-offset-2 ring-offset-background'
      : 'rounded-xl outline-none';
  // A pending jump scrolls on its own, so skip the scroll to the bottom.
  const conversationInitial =
    jumpToMessageId === undefined && messages.length > 0 ? 'instant' : false;

  return (
    <Conversation
      className="flex-1"
      initial={conversationInitial}
      key={conversationKey(messages, conversationId)}
    >
      <ConversationContent>
        {messages.length === 0 ? (
          <ThreadEmptyState
            activeError={activeError}
            hydrating={hydrating}
            onManageCredentials={onManageCredentials}
            onPickSuggestion={onPickSuggestion}
            onRetry={onRetry}
            resumable={resumable}
            retryPending={retryPending}
          />
        ) : (
          <div className="mx-auto flex w-full max-w-3xl flex-col gap-6">
            {messages.map((m, index) => {
              if (
                hideBlankLastAnswer &&
                m.role === 'assistant' &&
                m.id === lastAssistantId &&
                isBlank(m)
              ) {
                return null;
              }

              if (m.role === 'user') {
                return (
                  <UserMessage
                    className={
                      streaming && m.id === lastMessage?.id
                        ? MESSAGE_ENTRANCE
                        : undefined
                    }
                    highlighted={highlightedId === m.id}
                    key={m.id}
                    message={m}
                    onEdit={editQuestion}
                    reserveEdit
                  />
                );
              }

              const isLastAssistant = m.id === lastAssistantId;
              const activeAssistant =
                isLastAssistant &&
                lastMessage?.role === 'assistant' &&
                (streaming || activeStatus !== undefined);
              return (
                <div
                  className={[
                    messageAnchorClass(m.id),
                    activeAssistant ? MESSAGE_ENTRANCE : undefined,
                  ]
                    .filter(Boolean)
                    .join(' ')}
                  data-message-id={m.id}
                  id={`message-${m.id}`}
                  key={m.id}
                  tabIndex={-1}
                >
                  <AssistantMessage
                    actions={renderActions?.(m)}
                    {...(isLastAssistant
                      ? {
                          errorPart: activeError ?? m.metadata?.error,
                          onManageCredentials,
                          onRetry,
                          retryPending,
                        }
                      : { errorPart: m.metadata?.error })}
                    message={m}
                    pending={activeAssistant}
                    question={questionBefore(messages, index)}
                    shownCourses={shownCourses.get(m.id)}
                    statusPart={activeAssistant ? activeStatus : undefined}
                  />
                  <FollowUpSuggestions
                    followUps={followUps}
                    message={m}
                    onPick={onPickSuggestion}
                    settledLastMessageId={settledLastMessageId}
                  />
                </div>
              );
            })}
            {awaitingReply ? (
              <Message
                className={MESSAGE_ENTRANCE}
                from="assistant"
              >
                <MessageContent>
                  <ActivityLine label={t('activity.processing')} />
                </MessageContent>
              </Message>
            ) : null}
            {unanswered ? <UnansweredNotice onRetry={onRetry} /> : null}
          </div>
        )}
        {activeError && lastAssistantId === undefined && messages.length > 0 ? (
          <div className="mx-auto w-full max-w-3xl">
            <MessageError
              errorPart={activeError}
              onManageCredentials={onManageCredentials}
              onRetry={onRetry}
              retryPending={retryPending}
            />
          </div>
        ) : null}
      </ConversationContent>
      <ScrollToNewQuestion
        busy={streaming}
        questionId={lastQuestion?.id}
        queued={
          queuedQuestion !== undefined &&
          lastQuestion !== undefined &&
          lastText(lastQuestion) === queuedQuestion
        }
      />
      {messages.length === 0 ? null : <ConversationScrollButton />}
    </Conversation>
  );
};
