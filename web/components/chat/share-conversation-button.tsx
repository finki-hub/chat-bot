'use client';

import { Check, Copy, LoaderCircle, Share2 } from 'lucide-react';
import { type ReactNode, useState } from 'react';

import {
  type ActiveShareState,
  type ConversationShareState,
  type ConversationSharing,
  isActiveShare,
  shareLabel,
  useConversationSharing,
} from '@/components/chat/use-conversation-sharing';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogClose,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { IconButton } from '@/components/ui/icon-controls';
import { Input } from '@/components/ui/input';
import { analytics } from '@/lib/analytics';
import { type Translate } from '@/lib/i18n';
import { useT } from '@/lib/use-language';

// Phones and tablets only: on computers copying the link is quicker.
const hasShareMenu = (): boolean =>
  typeof navigator.share === 'function' &&
  matchMedia('(pointer: coarse)').matches;

const stopLabelFor = (t: Translate, state: ActiveShareState): string => {
  if (state.status === 'revoking') return t('header.shareRevoking');
  return state.revokeFailed
    ? t('header.shareRevokeFailed')
    : t('header.shareStop');
};

const ActiveShare = ({
  copyShareUrl,
  revoke,
  state,
}: {
  readonly copyShareUrl: () => Promise<void>;
  readonly revoke: () => Promise<void>;
  readonly state: ActiveShareState;
}) => {
  const t = useT();

  const copied = state.status === 'shared' && state.copied;
  const copyLabel = copied ? t('header.shareCopied') : t('header.shareCopy');
  const menuUrl = hasShareMenu() ? state.shareUrl : null;

  const openShareMenu = async (url: string): Promise<void> => {
    try {
      await navigator.share({ url });
      analytics.capture('share_link_sent');
    } catch (error) {
      // Closing the menu or tapping twice is not a failure. Some in-app browsers
      // refuse to open it.
      if (!(
        error instanceof DOMException &&
        ['AbortError', 'InvalidStateError'].includes(error.name)
      )) {
        await copyShareUrl();
      }
    }
  };

  return (
    <>
      {state.shareUrl === null ? null : (
        <Input
          aria-label={t('share.linkLabel')}
          className="font-mono"
          data-testid="share-url"
          name="share-url"
          onFocus={(event) => {
            event.currentTarget.select();
          }}
          readOnly
          value={state.shareUrl}
        />
      )}
      <DialogFooter className="sm:flex-wrap">
        <Button
          aria-busy={state.status === 'revoking'}
          disabled={state.status === 'revoking'}
          onClick={() => {
            void revoke();
          }}
          variant="outline"
        >
          {stopLabelFor(t, state)}
        </Button>
        {state.shareUrl === null ? null : (
          <Button
            aria-live="polite"
            disabled={state.status !== 'shared'}
            onClick={() => {
              void copyShareUrl();
            }}
            variant={menuUrl === null ? 'default' : 'outline'}
          >
            {copied ? (
              <Check aria-hidden="true" />
            ) : (
              <Copy aria-hidden="true" />
            )}
            {copyLabel}
          </Button>
        )}
        {menuUrl === null ? null : (
          <Button
            disabled={state.status !== 'shared'}
            onClick={() => {
              void openShareMenu(menuUrl);
            }}
          >
            <Share2 aria-hidden="true" />
            {t('share.send')}
          </Button>
        )}
      </DialogFooter>
    </>
  );
};

// Sharing makes the conversation readable by anyone with the link, so it only
// happens after the dialog says so and the user confirms.
export const ShareDialog = ({
  children,
  onCloseAutoFocus,
  onOpenChange,
  open,
  sharing,
}: {
  readonly children?: ReactNode;
  readonly onCloseAutoFocus?: (event: Event) => void;
  readonly onOpenChange: (open: boolean) => void;
  readonly open: boolean;
  readonly sharing: ConversationSharing;
}) => {
  const t = useT();

  const { copyShareUrl, revoke, share, state } = sharing;
  const active = isActiveShare(state);
  const pending = state.status === 'pending';

  return (
    <Dialog
      onOpenChange={onOpenChange}
      open={open}
    >
      {children}
      <DialogContent
        className="sm:max-w-md"
        onCloseAutoFocus={onCloseAutoFocus}
      >
        <DialogHeader>
          <DialogTitle>
            {active ? t('share.titleShared') : t('header.share')}
          </DialogTitle>
          <DialogDescription>{t('share.description')}</DialogDescription>
        </DialogHeader>
        {active ? (
          <ActiveShare
            copyShareUrl={copyShareUrl}
            revoke={revoke}
            state={state}
          />
        ) : (
          <>
            {state.status === 'failed' ? (
              <p
                className="text-sm text-destructive"
                role="alert"
              >
                {t('header.shareFailed')}
              </p>
            ) : null}
            <DialogFooter>
              <DialogClose asChild>
                <Button variant="outline">{t('common.cancel')}</Button>
              </DialogClose>
              <Button
                aria-busy={pending}
                disabled={pending}
                onClick={() => {
                  void share();
                }}
              >
                {pending ? (
                  <LoaderCircle
                    aria-hidden="true"
                    className="animate-spin"
                  />
                ) : null}
                {pending ? t('header.sharePending') : t('share.create')}
              </Button>
            </DialogFooter>
          </>
        )}
      </DialogContent>
    </Dialog>
  );
};

// A shared conversation is public, so the header says so at a glance.
export const ActiveShareDot = ({
  state,
}: {
  readonly state: ConversationShareState;
}) =>
  isActiveShare(state) ? (
    <span
      aria-hidden="true"
      className="absolute right-1.5 top-1.5 size-2 rounded-full bg-primary ring-2 ring-background"
      data-testid="share-active"
    />
  ) : null;

export const ShareConversationButton = ({
  conversationId,
  sharing,
}: {
  readonly conversationId: null | string;
  // Passed when several controls (phone menu, desktop bar) share one state.
  readonly sharing?: ConversationSharing;
}) => {
  const t = useT();

  const own = useConversationSharing(
    sharing === undefined ? conversationId : null,
  );
  const shown = sharing ?? own;
  const [open, setOpen] = useState(false);
  const checking = shown.state.status === 'checking';
  const label = shareLabel(t, shown.state);

  return (
    <ShareDialog
      onOpenChange={setOpen}
      open={open}
      sharing={shown}
    >
      <IconButton
        aria-busy={checking}
        aria-haspopup="dialog"
        aria-label={label}
        className="relative"
        disabled={conversationId === null || checking}
        onClick={() => {
          setOpen(true);
        }}
        title={label}
      >
        {checking ? (
          <LoaderCircle
            aria-hidden="true"
            className="h-5 w-5 animate-spin"
          />
        ) : (
          <Share2
            aria-hidden="true"
            className="h-5 w-5"
          />
        )}
        <ActiveShareDot state={shown.state} />
      </IconButton>
    </ShareDialog>
  );
};
