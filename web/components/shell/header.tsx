import type { Ref } from 'react';

import { PanelLeft, Plus } from 'lucide-react';

import type { ConversationSharing } from '@/components/chat/use-conversation-sharing';
import type { MyUIMessage } from '@/lib/api-types';

import { ConversationMenu } from '@/components/chat/conversation-menu';
import { LanguageMenu } from '@/components/shell/language-menu';
import { ThemeToggle } from '@/components/shell/theme-toggle';
import { IconButton, IconLink } from '@/components/ui/icon-controls';
import { useT } from '@/lib/use-language';

export type HeaderProps = {
  // The open conversation; phones show it here instead of in a second bar.
  conversation?: {
    readonly exportDisabled?: boolean;
    readonly messages: readonly MyUIMessage[];
    readonly sharing: ConversationSharing;
    readonly title: string;
  };
  onNewChat?: () => void;
  onToggleSidebar: () => void;
  sidebarOpen?: boolean;
  sidebarTriggerRef?: Ref<HTMLButtonElement>;
};

const GitHubIcon = () => (
  <svg
    aria-hidden="true"
    className="h-5 w-5"
    fill="currentColor"
    viewBox="0 0 24 24"
  >
    <path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.305-5.467-1.334-5.467-5.931 0-1.311.469-2.381 1.236-3.221-.124-.303-.535-1.524.117-3.176 0 0 1.008-.322 3.301 1.23A11.509 11.509 0 0112 5.803c1.02.005 2.047.138 3.006.404 2.291-1.552 3.297-1.23 3.297-1.23.653 1.653.242 2.874.118 3.176.77.84 1.235 1.911 1.235 3.221 0 4.609-2.807 5.624-5.479 5.921.43.372.823 1.102.823 2.222 0 1.606-.014 2.898-.014 3.293 0 .322.216.694.825.576C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12" />
  </svg>
);

export const Header = ({
  conversation,
  onNewChat,
  onToggleSidebar,
  sidebarOpen,
  sidebarTriggerRef,
}: HeaderProps) => {
  const t = useT();

  return (
    <header className="z-30 shrink-0 border-b border-border/60 bg-background pt-[env(safe-area-inset-top)]">
      <div className="flex min-h-14 flex-wrap items-center gap-2 px-3 py-1.5 sm:h-14 sm:flex-nowrap sm:gap-3 sm:px-4 sm:py-0 sideways:h-12 sideways:min-h-12">
        <IconButton
          aria-expanded={sidebarOpen}
          aria-label={t('header.toggleSidebar')}
          onClick={onToggleSidebar}
          ref={sidebarTriggerRef}
        >
          <PanelLeft
            aria-hidden="true"
            className="h-5 w-5"
          />
        </IconButton>
        <img
          alt={t('app.title')}
          className="hidden h-9 w-9 shrink-0 object-contain roomy:block"
          src="/logo.png"
        />
        <h1
          className={`min-w-24 flex-1 truncate text-base font-bold leading-tight tracking-tight sm:min-w-0 sm:text-lg ${
            conversation === undefined ? '' : 'compact:sr-only'
          }`}
        >
          {t('header.title')}
        </h1>
        {conversation === undefined ? null : (
          <p
            className="min-w-0 flex-1 truncate text-sm font-semibold tracking-tight roomy:hidden"
            data-testid="header-conversation-title"
            title={conversation.title}
          >
            {conversation.title}
          </p>
        )}
        <div className="ml-auto flex shrink-0 items-center gap-2">
          <IconLink
            className="hidden roomy:inline-flex"
            href="https://github.com/finki-hub/chat-bot"
            rel="noopener noreferrer"
            target="_blank"
            title={t('header.github')}
          >
            <GitHubIcon />
          </IconLink>
          {conversation === undefined ? null : (
            <div className="flex items-center gap-2 roomy:hidden">
              <ConversationMenu
                exportDisabled={conversation.exportDisabled}
                messages={conversation.messages}
                sharing={conversation.sharing}
                title={conversation.title}
              />
              {onNewChat === undefined ? null : (
                <IconButton
                  aria-label={t('sidebar.new')}
                  onClick={onNewChat}
                  title={t('sidebar.new')}
                >
                  <Plus
                    aria-hidden="true"
                    className="h-5 w-5"
                  />
                </IconButton>
              )}
            </div>
          )}
          {/* On upright phones the open conversation's controls take its place. */}
          <div
            className={`flex items-center gap-2 ${conversation === undefined ? '' : 'max-sm:hidden'}`}
          >
            <LanguageMenu />
            <ThemeToggle />
          </div>
        </div>
      </div>
    </header>
  );
};
