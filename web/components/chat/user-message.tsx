import { Pencil } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';

import type { MyUIMessage } from '@/lib/api-types';

import { Message, MessageContent } from '@/components/ai-elements/message';
import { LengthNotice } from '@/components/chat/length-notice';
import { Button } from '@/components/ui/button';
import { ControlTooltip } from '@/components/ui/icon-controls';
import { Textarea } from '@/components/ui/textarea';
import { joinText } from '@/lib/message-parts';
import { questionTooLong } from '@/lib/question-length';
import { useT } from '@/lib/use-language';

// A sent question. With `onEdit` it can be changed and resent, which replaces
// everything after it; the control shows on hover or focus.
export const UserMessage = ({
  className,
  highlighted = false,
  message,
  onEdit,
  reserveEdit = false,
}: {
  className?: string;
  highlighted?: boolean;
  message: MyUIMessage;
  onEdit?: (messageId: string, text: string) => void;
  // Keeps the edit button's place while a question cannot be edited yet, so the
  // text does not wrap anew later.
  reserveEdit?: boolean;
}) => {
  const t = useT();

  const text = joinText(message);
  const [draft, setDraft] = useState<null | string>(null);
  const next = draft?.trim() ?? '';
  const canSend = next !== '' && next !== text.trim() && !questionTooLong(next);
  const editing = draft !== null;
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const anchorClassName = highlighted
    ? 'rounded-xl outline-none ring-2 ring-primary/50 ring-offset-2 ring-offset-background'
    : 'rounded-xl outline-none';

  // Opening the editor puts the cursor after the existing text.
  useEffect(() => {
    const input = inputRef.current;

    if (!editing || input === null) {
      return;
    }

    input.focus();
    input.setSelectionRange(input.value.length, input.value.length);
  }, [editing]);

  if (draft !== null && onEdit !== undefined) {
    return (
      <Message
        className={[anchorClassName, className].filter(Boolean).join(' ')}
        data-message-id={message.id}
        data-question=""
        from="user"
        id={`message-${message.id}`}
        tabIndex={-1}
      >
        <form
          className="flex w-full min-w-72 flex-col gap-2"
          data-testid="edit-question"
          onSubmit={(event) => {
            event.preventDefault();
            if (!canSend) {
              return;
            }

            setDraft(null);
            onEdit(message.id, next);
          }}
        >
          <Textarea
            aria-label={t('message.editLabel')}
            className="min-h-20"
            name="message-edit"
            onChange={(event) => {
              setDraft(event.target.value);
            }}
            onKeyDown={(event) => {
              if (event.key === 'Escape') {
                setDraft(null);
              }
            }}
            ref={inputRef}
            value={draft}
          />
          <LengthNotice question={next} />
          <div className="flex justify-end gap-2">
            <Button
              onClick={() => {
                setDraft(null);
              }}
              size="sm"
              type="button"
              variant="outline"
            >
              {t('common.cancel')}
            </Button>
            <Button
              disabled={!canSend}
              size="sm"
              type="submit"
            >
              {t('message.resend')}
            </Button>
          </div>
        </form>
      </Message>
    );
  }

  return (
    <Message
      className={[anchorClassName, className].filter(Boolean).join(' ')}
      data-message-id={message.id}
      data-question=""
      from="user"
      id={`message-${message.id}`}
      tabIndex={-1}
    >
      {/* The control sits beside the bubble, so it adds no height to the thread. */}
      <div className="flex max-w-full items-start justify-end gap-1">
        {onEdit === undefined && reserveEdit ? (
          <span
            aria-hidden="true"
            className="size-11 shrink-0 sm:pointer-fine:size-8"
          />
        ) : null}
        {onEdit === undefined ? null : (
          <ControlTooltip label={t('message.edit')}>
            <button
              aria-label={t('message.edit')}
              className="inline-flex size-11 shrink-0 items-center justify-center rounded-md text-muted-foreground opacity-0 transition-opacity hover:bg-muted hover:text-foreground focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring group-hover:opacity-100 pointer-coarse:opacity-100 sm:pointer-fine:size-8"
              data-testid="edit-question-button"
              onClick={() => {
                setDraft(text);
              }}
              type="button"
            >
              <Pencil
                aria-hidden="true"
                className="size-3.5"
              />
            </button>
          </ControlTooltip>
        )}
        <MessageContent>
          {/* Shown as typed: as Markdown, "vector<int>" would lose "<int>". */}
          <p className="wrap-anywhere whitespace-pre-wrap">{text}</p>
        </MessageContent>
      </div>
    </Message>
  );
};
