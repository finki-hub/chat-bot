import { Bookmark } from 'lucide-react';
import { type ReactNode, useState } from 'react';

import type { MaybeAsyncAction } from '@/lib/action-result';
import type { ConversationRow } from '@/lib/conversation-types';

import { ConversationRowActions } from '@/components/shell/conversation-row-actions';
import { Button } from '@/components/ui/button';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Input } from '@/components/ui/input';
import { Spinner } from '@/components/ui/spinner';
import { fireAndForget } from '@/lib/async';
import {
  type ConversationGroup,
  groupConversationsByDate,
} from '@/lib/conversation-groups';
import { shortDateTime } from '@/lib/server-time';
import { useT } from '@/lib/use-language';

// The full title, which the row cuts off, and the last activity, which tells
// apart chats that asked the same thing.
const rowTooltip = ({ title, updatedAt }: ConversationRow): string => {
  const time = updatedAt === undefined ? null : shortDateTime(updatedAt);

  return time === null ? title : `${title}\n${time}`;
};

const titleKey = (title: string): string =>
  title.trim().toLocaleLowerCase('mk');

// Titles that several chats share; those rows also show their time.
const repeatedTitles = (
  conversations: readonly ConversationRow[],
): ReadonlySet<string> => {
  const seen = new Set<string>();
  const repeated = new Set<string>();

  for (const { title } of conversations) {
    const key = titleKey(title);
    (seen.has(key) ? repeated : seen).add(key);
  }

  return repeated;
};

// Saved chats sit in a tinted card with a bookmark, apart from the date groups.
const ConversationGroupSection = ({
  group,
  renderRow,
}: {
  group: ConversationGroup;
  renderRow: (conversation: ConversationRow) => ReactNode;
}) => {
  const saved = group.key === 'pinned';

  return (
    <section
      aria-label={group.label}
      className={
        saved ? 'rounded-xl border border-primary/15 bg-primary/5 p-1' : ''
      }
      data-testid={saved ? 'saved-conversations' : undefined}
    >
      <h3
        className={
          saved
            ? 'flex items-center gap-1.5 px-2 pb-1 pt-1 text-xs font-semibold text-primary'
            : 'px-2.5 pb-1 text-xs font-medium text-muted-foreground'
        }
      >
        {saved ? (
          <Bookmark
            aria-hidden="true"
            className="size-3.5 fill-current"
          />
        ) : null}
        {group.label}
      </h3>
      <ul className="flex flex-col gap-1">
        {group.conversations.map(renderRow)}
      </ul>
    </section>
  );
};

// Shows the open chat when no part of its row is visible, so a click never moves
// the list. Only the list scrolls: scrollIntoView could also shift the page.
const revealRow = (row: HTMLLIElement | null) => {
  const list = row?.closest<HTMLElement>('[data-conversation-scroll]');

  if (!row || !list) {
    return;
  }

  const { bottom, height, top } = list.getBoundingClientRect();
  const rowBox = row.getBoundingClientRect();

  if (height === 0 || (rowBox.bottom > top && rowBox.top < bottom)) {
    return;
  }

  // The phone drawer opens with a zoom, which scales what is measured here.
  const scale = height / list.offsetHeight;
  list.scrollTop += (rowBox.top - top - (height - rowBox.height) / 2) / scale;
};

export type ConversationListProps = {
  activeId: null | string;
  conversations: ConversationRow[];
  generatingTitleId?: null | string;
  onDelete: MaybeAsyncAction<[id: string]>;
  onGenerateTitle?: (id: string) => void;
  onPin?: MaybeAsyncAction<[id: string, pinned: boolean]>;
  onRename: MaybeAsyncAction<[id: string, title: string]>;
  onSelect: (id: string) => void;
};

export const ConversationList = ({
  activeId,
  conversations,
  generatingTitleId = null,
  onDelete,
  onGenerateTitle,
  onPin,
  onRename,
  onSelect,
}: ConversationListProps) => {
  const t = useT();

  const [renameTarget, setRenameTarget] = useState<ConversationRow | null>(
    null,
  );
  const [renameValue, setRenameValue] = useState('');
  const [renameFailed, setRenameFailed] = useState(false);
  const [renamePending, setRenamePending] = useState(false);
  const [pendingDelete, setPendingDelete] = useState<ConversationRow | null>(
    null,
  );
  const openRename = (conversation: ConversationRow) => {
    setRenameFailed(false);
    setRenameTarget(conversation);
    setRenameValue(conversation.title);
  };

  const submitRename = async (): Promise<void> => {
    const next = renameValue.trim();
    if (renamePending || renameTarget === null || next.length === 0) {
      return;
    }
    setRenameFailed(false);
    setRenamePending(true);
    try {
      const renamed = await onRename(renameTarget.id, next);
      if (renamed === false) {
        setRenameFailed(true);
        return;
      }
      setRenameTarget(null);
    } finally {
      setRenamePending(false);
    }
  };

  const groups = groupConversationsByDate(t, conversations);
  const repeated = repeatedTitles(conversations);
  const distinguishingTime = ({
    title,
    updatedAt,
  }: ConversationRow): null | string =>
    updatedAt === undefined || !repeated.has(titleKey(title))
      ? null
      : shortDateTime(updatedAt);

  const renderRow = (c: ConversationRow) => (
    <li
      aria-current={c.id === activeId ? 'true' : undefined}
      className={`group relative isolate flex items-center justify-between gap-1 rounded-lg px-2.5 text-sm pointer-fine:py-1.5 text-foreground/80 transition-colors duration-150 hover:bg-muted/70 has-data-[state=open]:bg-muted/70 ${
        c.id === activeId ? 'bg-muted font-medium text-foreground' : ''
      }`}
      data-testid={`conversation-${c.id}`}
      key={c.id}
      ref={c.id === activeId ? revealRow : undefined}
      // On the row: on the button, screen readers would read the title twice.
      title={rowTooltip(c)}
    >
      {/* With a mouse the menu shows on hover; its room is kept free so the
          title does not wrap differently under the pointer. */}
      <button
        className="min-h-11 min-w-0 flex-1 rounded-md text-left outline-none before:absolute before:inset-0 before:rounded-lg before:content-[''] focus-visible:before:ring-2 focus-visible:before:ring-ring/50 pointer-fine:min-h-0 pointer-fine:pr-7"
        onClick={() => {
          onSelect(c.id);
        }}
        type="button"
      >
        {c.titlePending === true ? (
          <span
            aria-busy="true"
            className="line-clamp-2 text-shimmer"
            data-testid="title-pending"
          >
            {c.title}
          </span>
        ) : (
          <>
            <span className="line-clamp-2 break-words">{c.title}</span>
            {distinguishingTime(c) === null ? null : (
              <span className="block text-xs font-normal tabular-nums text-muted-foreground">
                {distinguishingTime(c)}
              </span>
            )}
          </>
        )}
      </button>
      <div className="relative z-10 flex shrink-0 pointer-fine:absolute pointer-fine:inset-y-0 pointer-fine:right-1 pointer-fine:items-center">
        <ConversationRowActions
          conversation={c}
          generatingTitleId={generatingTitleId}
          onDeleteAction={setPendingDelete}
          onGenerateTitle={onGenerateTitle}
          onPin={onPin}
          onRenameAction={openRename}
        />
      </div>
    </li>
  );

  const confirmDelete = () =>
    pendingDelete === null ? undefined : onDelete(pendingDelete.id);

  return (
    <>
      {groups === null ? (
        <ul className="flex flex-col gap-1">{conversations.map(renderRow)}</ul>
      ) : (
        <div className="flex flex-col gap-3">
          {groups.map((group) => (
            <ConversationGroupSection
              group={group}
              key={group.key}
              renderRow={renderRow}
            />
          ))}
        </div>
      )}

      <Dialog
        onOpenChange={(open) => {
          if (!open && !renamePending) {
            setRenameTarget(null);
          }
        }}
        open={renameTarget !== null}
      >
        <DialogContent
          aria-describedby={undefined}
          className="sm:max-w-sm"
        >
          <DialogHeader>
            <DialogTitle>{t('conversation.renameTitle')}</DialogTitle>
          </DialogHeader>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              fireAndForget(submitRename());
            }}
          >
            <Input
              aria-label={t('conversation.renamePrompt')}
              autoComplete="off"
              disabled={renamePending}
              name="conversation-title"
              onChange={(e) => {
                setRenameFailed(false);
                setRenameValue(e.target.value);
              }}
              value={renameValue}
            />
            {renameFailed ? (
              <p
                className="mt-3 rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive"
                role="alert"
              >
                {t('conversation.renameError')}
              </p>
            ) : null}
            <DialogFooter className="mt-4">
              <Button
                disabled={renamePending}
                onClick={() => {
                  setRenameFailed(false);
                  setRenameTarget(null);
                }}
                type="button"
                variant="outline"
              >
                {t('common.cancel')}
              </Button>
              <Button
                aria-busy={renamePending || undefined}
                data-testid="confirm-rename"
                disabled={renamePending || renameValue.trim().length === 0}
                type="submit"
              >
                {renamePending ? <Spinner aria-hidden="true" /> : null}
                {t('common.save')}
              </Button>
            </DialogFooter>
          </form>
        </DialogContent>
      </Dialog>

      <ConfirmDialog
        confirmLabel={t('conversation.delete')}
        description={t('conversation.deleteDescription')}
        destructive
        errorMessage={t('conversation.deleteError')}
        onConfirm={confirmDelete}
        onOpenChange={(open) => {
          if (!open) {
            setPendingDelete(null);
          }
        }}
        open={pendingDelete !== null}
        title={t('conversation.deleteTitle')}
      />
    </>
  );
};
