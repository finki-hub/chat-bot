import {
  type KeyboardEvent,
  type MouseEvent,
  type Ref,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react';

import type { ModelDescriptor } from '@/lib/api-types';

import {
  ComposerActions,
  type ComposerStatus,
} from '@/components/chat/composer-actions';
import { LengthNotice } from '@/components/chat/length-notice';
import { QueuedNotice } from '@/components/chat/queued-notice';
import { analytics } from '@/lib/analytics';
import { useDraft } from '@/lib/composer-drafts';
import { type Translate, translators } from '@/lib/i18n';
import {
  groupModelsByProvider,
  isModelAvailable,
  isSponsoredModel,
} from '@/lib/model-catalog';
import { questionTooLong } from '@/lib/question-length';
import { STARTER_TOPICS, withOpening } from '@/lib/starter-questions';
import { useHeldQuestion } from '@/lib/use-held-question';
import { useT } from '@/lib/use-language';

const TYPEAHEAD_CONTROL_SELECTOR =
  'input, textarea, select, [role="combobox"], [role="listbox"], [role="option"], [role="menu"], [role="menuitem"], [role="tree"], [role="treeitem"]';

// In every language, since a draft outlives a change of language.
const OPENINGS = Object.values(translators).flatMap((translate) =>
  STARTER_TOPICS.map((topic) => translate(topic.opening)),
);

// Touch keyboards have no Shift+Enter, so Enter adds a line there and the
// send button submits. A tablet with a trackpad or mouse attached hovers, so
// Enter sends there. IME composition also uses Enter to confirm a word.
const TOUCH_ONLY_QUERY = '(pointer: coarse) and (any-hover: none)';

const submitsOnEnter = (e: KeyboardEvent<HTMLTextAreaElement>): boolean =>
  e.key === 'Enter' &&
  !e.shiftKey &&
  !e.nativeEvent.isComposing &&
  !(typeof matchMedia === 'function' && matchMedia(TOUCH_ONLY_QUERY).matches);

export type ComposerHandle = {
  // Writes the start of a question and leaves the cursor after it.
  startQuestion: (opening: string) => void;
};

export type ComposerProps = {
  answerFailed?: boolean;
  availableProviders: ReadonlySet<string>;
  conversationId?: null | string;
  credentialsError?: boolean;
  credentialsLoading: boolean;
  disabled?: boolean;
  handleRef?: Ref<ComposerHandle>;
  model: string;
  models: readonly ModelDescriptor[];
  modelsError?: boolean;
  modelsLoading?: boolean;
  onModelChange: (model: string) => void;
  onReasoningChange: (reasoning: boolean) => void;
  onStop: () => void;
  // `queued`: it waited for an answer to finish, or for the models.
  onSubmit: (text: string, queued: boolean) => Promise<boolean>;
  reasoning: boolean;
  showDisclaimer?: boolean;
  status: ComposerStatus;
};

// Phones show the notice only on a new chat, where it costs no reading room.
const Disclaimer = ({ shown }: { shown: boolean }) => {
  const t = useT();

  return (
    // The wrapper hides it, since short screens give the text its own display.
    <div className={shown ? undefined : 'compact:hidden'}>
      <p className="mt-2 text-balance text-center text-xs text-muted-foreground [@media(max-height:500px)]:mt-1 [@media(max-height:500px)]:line-clamp-1">
        {t('composer.disclaimer')}
      </p>
    </div>
  );
};

const modelPlaceholderText = (
  t: Translate,
  {
    credentialsError,
    modelsError,
    modelsLoading,
  }: {
    credentialsError: boolean;
    modelsError: boolean;
    modelsLoading: boolean;
  },
): string => {
  if (modelsLoading) {
    return t('composer.modelsLoading');
  }
  if (modelsError) {
    return t('composer.modelsError');
  }
  if (credentialsError) {
    return t('composer.credentialsError');
  }
  return t('composer.model');
};

type UseSubmissionOptions = {
  readonly answerable: boolean;
  readonly answerFailed: boolean;
  // The connection dropped; the finished answer may still be loaded.
  readonly answerPending: boolean;
  readonly clear: () => void;
  readonly conversationId: null | string;
  readonly disabled: boolean;
  readonly isBusy: boolean;
  readonly loading: boolean;
  readonly modelAvailable: boolean;
  readonly onStop: () => void;
  readonly onSubmit: (text: string, queued: boolean) => Promise<boolean>;
  readonly value: string;
};

// Sends the question now, or holds it until the models load or the current
// answer is finished.
const useSubmission = ({
  answerable,
  answerFailed,
  answerPending,
  clear,
  conversationId,
  disabled,
  isBusy,
  loading,
  modelAvailable,
  onStop,
  onSubmit,
  value,
}: UseSubmissionOptions) => {
  const [submitting, setSubmitting] = useState(false);
  // State updates too late to stop a second click in the same frame.
  const submittingRef = useRef(false);
  const sendable = value.trim() !== '' && !questionTooLong(value.trim());
  const modelPending = !modelAvailable && loading;
  const submitBlocked = [
    submitting,
    disabled,
    !modelAvailable && !modelPending,
    !sendable,
  ].some(Boolean);

  const lock = (locked: boolean): void => {
    submittingRef.current = locked;
    setSubmitting(locked);
  };

  const submit = async (afterWait: boolean): Promise<void> => {
    if (submittingRef.current) {
      return;
    }
    lock(true);
    try {
      const accepted = await onSubmit(value.trim(), afterWait);
      if (accepted) {
        clear();
      }
    } finally {
      lock(false);
    }
  };

  const { cancel, held, hold } = useHeldQuestion({
    answerFailed,
    answerPending,
    conversationId,
    ready: modelAvailable && !isBusy,
    send: () => submit(true),
    text: value,
    unanswerable: [disabled, !modelPending && !answerable].some(Boolean),
  });
  // Until the models load, the button can still take the question back.
  const waiting = held && !submitting && !isBusy;
  const queued = held && isBusy;

  const requestSubmit = (): void => {
    if (submitBlocked || (isBusy && answerFailed)) {
      return;
    }
    if (isBusy) {
      if (!queued) {
        analytics.capture('question_queued');
      }
      hold(true);
    } else if (modelPending) {
      hold(false);
    } else {
      void submit(false);
    }
  };

  const onButtonClick = (event: MouseEvent) => {
    // The first click of a double-click turned the button into Stop, so the second
    // would stop the answer just asked for.
    if (event.detail > 1) {
      return;
    }
    if (isBusy) {
      cancel();
      onStop();
    } else if (waiting) {
      cancel();
    } else {
      requestSubmit();
    }
  };

  return {
    cancel,
    canQueue: isBusy && !queued && !answerFailed && !submitBlocked,
    onButtonClick,
    queued,
    requestSubmit,
    submitBlocked,
    waiting,
  };
};

export const Composer = ({
  answerFailed = false,
  availableProviders,
  conversationId = null,
  credentialsError,
  credentialsLoading,
  disabled,
  handleRef,
  model,
  models,
  modelsError,
  modelsLoading,
  onModelChange,
  onReasoningChange,
  onStop,
  onSubmit,
  reasoning,
  showDisclaimer = true,
  status,
}: ComposerProps) => {
  const t = useT();

  const [value, setValue] = useDraft(conversationId);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  useImperativeHandle(
    handleRef,
    () => ({
      startQuestion: (opening) => {
        setValue(withOpening(value, opening, OPENINGS));
        textareaRef.current?.focus();
        // A new text puts the cursor at its end by itself, the same text does not.
        textareaRef.current?.setSelectionRange(value.length, value.length);
      },
    }),
    [setValue, value],
  );
  const isBusy = status === 'streaming' || status === 'submitted';
  const groups = useMemo(() => groupModelsByProvider(models), [models]);
  const noModels = models.length === 0;
  const selectedModel = models.find((entry) => entry.id === model);
  const selectedModelAvailable =
    selectedModel !== undefined &&
    isModelAvailable(selectedModel, availableProviders);
  const hasSponsoredAccess = models.some(isSponsoredModel);
  const modelSelectDisabled = [
    disabled,
    modelsLoading,
    credentialsError === true && !hasSponsoredAccess,
    credentialsLoading && !hasSponsoredAccess,
    noModels,
  ].some(Boolean);
  const modelPlaceholder = modelPlaceholderText(t, {
    credentialsError: credentialsError === true && !hasSponsoredAccess,
    modelsError: modelsError === true,
    modelsLoading: modelsLoading === true,
  });

  // Keep the input ready for typing on desktop: focus on mount and whenever a
  // response finishes (status returns to `ready`). Skip on small screens (so the
  // mobile keyboard does not pop up) and while a modal is open.
  const focusInput = useCallback(() => {
    if (document.querySelector('[role="dialog"]') !== null) {
      return;
    }
    if (
      typeof matchMedia === 'function' &&
      matchMedia('(min-width: 768px)').matches
    ) {
      textareaRef.current?.focus();
    }
  }, []);

  useEffect(() => {
    if (status === 'ready') {
      focusInput();
    }
  }, [status, focusInput]);

  // Start typing anywhere on the page to focus the composer, so the first
  // keystroke lands in the input even when it was never focused. Skip shortcuts
  // and non-character keys, and stay out of the way of other editable fields.
  useEffect(() => {
    const onTypeAhead = (e: globalThis.KeyboardEvent) => {
      if (
        e.defaultPrevented ||
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        e.key.length !== 1
      ) {
        return;
      }
      const active = document.activeElement;
      const hasFocusedControl =
        active !== null &&
        active !== document.body &&
        active !== document.documentElement;
      const consumesTyping =
        active instanceof HTMLElement &&
        (active.isContentEditable ||
          active.matches(TYPEAHEAD_CONTROL_SELECTOR));
      if (
        consumesTyping ||
        (hasFocusedControl && e.key === ' ') ||
        document.querySelector('[role="dialog"]') !== null
      ) {
        return;
      }
      textareaRef.current?.focus();
    };

    document.addEventListener('keydown', onTypeAhead);
    return () => {
      document.removeEventListener('keydown', onTypeAhead);
    };
  }, []);

  const {
    cancel,
    canQueue,
    onButtonClick,
    queued,
    requestSubmit,
    submitBlocked,
    waiting,
  } = useSubmission({
    answerable: models.some((entry) =>
      isModelAvailable(entry, availableProviders),
    ),
    answerFailed,
    answerPending: status === 'error',
    clear: () => {
      setValue('');
      focusInput();
    },
    conversationId,
    disabled: disabled === true,
    isBusy,
    loading: modelsLoading === true || credentialsLoading,
    modelAvailable: selectedModelAvailable,
    onStop,
    onSubmit,
    value,
  });

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (!submitsOnEnter(e)) {
      return;
    }

    e.preventDefault();
    requestSubmit();
  };

  return (
    <div className="bg-background px-3 pb-[max(0.75rem,env(safe-area-inset-bottom))] pt-2 sm:px-4 sideways:pb-[max(0.5rem,env(safe-area-inset-bottom))] sideways:pt-1">
      <div className="mx-auto w-full max-w-3xl">
        <div className="flex flex-col sideways:flex-row sideways:flex-wrap sideways:items-end sideways:[&>[data-composer-note]]:order-first sideways:[&>[data-composer-note]]:basis-full rounded-3xl border border-input bg-card shadow-lg shadow-black/5 transition-[color,box-shadow] focus-within:border-foreground/25 focus-within:ring-2 focus-within:ring-foreground/[0.06] dark:shadow-black/25">
          <textarea
            aria-label={t('composer.message')}
            autoComplete="off"
            className="field-sizing-content max-h-48 min-h-11 w-full sideways:max-h-24 sideways:pb-3.5 sideways:w-auto sideways:min-w-40 sideways:flex-1 resize-none bg-transparent px-4 pt-3 pb-1 text-base outline-none placeholder:text-muted-foreground disabled:opacity-50 md:pointer-fine:text-sm"
            data-testid="composer-input"
            disabled={disabled}
            name="message"
            onChange={(e) => {
              setValue(e.target.value);
            }}
            onKeyDown={onKeyDown}
            placeholder={t('composer.placeholder')}
            ref={textareaRef}
            rows={1}
            value={value}
          />
          <LengthNotice question={value.trim()} />
          <output className="sr-only">
            {queued ? t('composer.queued') : null}
          </output>
          {queued ? (
            <QueuedNotice
              onCancel={() => {
                cancel();
                focusInput();
              }}
            />
          ) : null}
          <ComposerActions
            availableProviders={availableProviders}
            disabled={disabled}
            groups={groups}
            isBusy={[isBusy, waiting].some(Boolean)}
            model={model}
            modelPlaceholder={modelPlaceholder}
            modelSelectDisabled={modelSelectDisabled}
            modelsLoading={modelsLoading}
            onButtonClick={onButtonClick}
            onModelChange={onModelChange}
            onQueue={
              canQueue
                ? () => {
                    requestSubmit();
                    focusInput();
                  }
                : undefined
            }
            onReasoningChange={onReasoningChange}
            reasoning={reasoning}
            showModelPlaceholder={
              modelsLoading === true ||
              modelsError === true ||
              (credentialsError === true && !hasSponsoredAccess)
            }
            status={waiting ? 'submitted' : status}
            submitDisabled={!isBusy && submitBlocked}
          />
        </div>
        <Disclaimer shown={showDisclaimer} />
      </div>
    </div>
  );
};
