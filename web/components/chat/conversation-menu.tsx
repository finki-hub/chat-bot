'use client';

import { Download, Ellipsis, Share2 } from 'lucide-react';
import { useRef, useState } from 'react';

import type { MyUIMessage } from '@/lib/api-types';

import {
  ActiveShareDot,
  ShareDialog,
} from '@/components/chat/share-conversation-button';
import {
  type ConversationSharing,
  isActiveShare,
  shareLabel,
} from '@/components/chat/use-conversation-sharing';
import { LanguageOptions } from '@/components/shell/language-menu';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { IconButton } from '@/components/ui/icon-controls';
import { exportConversation } from '@/lib/conversation-export';
import { useT } from '@/lib/use-language';

type ConversationMenuProps = {
  readonly exportDisabled?: boolean;
  readonly messages: readonly MyUIMessage[];
  readonly sharing: ConversationSharing;
  readonly title: string;
};

// Sharing and downloading behind one button, so a phone has room for the name.
export const ConversationMenu = ({
  exportDisabled = false,
  messages,
  sharing,
  title,
}: ConversationMenuProps) => {
  const t = useT();

  const [shareOpen, setShareOpen] = useState(false);
  const triggerRef = useRef<HTMLButtonElement>(null);

  return (
    <ShareDialog
      onCloseAutoFocus={(event) => {
        event.preventDefault();
        triggerRef.current?.focus();
      }}
      onOpenChange={setShareOpen}
      open={shareOpen}
      sharing={sharing}
    >
      <DropdownMenu>
        <DropdownMenuTrigger asChild>
          <IconButton
            aria-label={
              isActiveShare(sharing.state)
                ? `${t('conversation.actions')}: ${shareLabel(t, sharing.state)}`
                : t('conversation.actions')
            }
            className="relative"
            ref={triggerRef}
          >
            <Ellipsis
              aria-hidden="true"
              className="h-5 w-5"
            />
            <ActiveShareDot state={sharing.state} />
          </IconButton>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          className="min-w-48"
          collisionPadding={12}
        >
          <DropdownMenuItem
            className="min-h-11"
            disabled={sharing.state.status === 'checking'}
            onSelect={() => {
              setShareOpen(true);
            }}
          >
            <Share2 aria-hidden="true" />
            {shareLabel(t, sharing.state)}
          </DropdownMenuItem>
          <DropdownMenuItem
            className="min-h-11"
            disabled={exportDisabled || messages.length === 0}
            onSelect={() => {
              exportConversation(t, title, messages);
            }}
          >
            <Download aria-hidden="true" />
            {t('header.export')}
          </DropdownMenuItem>
          {/* The header has no room for the language button on upright phones. */}
          <div className="sm:hidden">
            <DropdownMenuSeparator />
            <LanguageOptions />
          </div>
        </DropdownMenuContent>
      </DropdownMenu>
    </ShareDialog>
  );
};
