import type { ConversationSharing } from '@/components/chat/use-conversation-sharing';
import type { MyUIMessage } from '@/lib/api-types';

import { ExportConversationButton } from '@/components/chat/export-conversation-button';
import { ShareConversationButton } from '@/components/chat/share-conversation-button';
import { useT } from '@/lib/use-language';

type ConversationContextBarProps = {
  readonly conversationId: string;
  // A partial answer while one streams.
  readonly exportDisabled?: boolean;
  readonly messages: readonly MyUIMessage[];
  readonly sharing: ConversationSharing;
  readonly title: string;
};

export const ConversationContextBar = ({
  conversationId,
  exportDisabled = false,
  messages,
  sharing,
  title,
}: ConversationContextBarProps) => {
  const t = useT();

  return (
    <section
      aria-label={t('conversation.contextLabel')}
      // On phones the app header carries the title and share control instead.
      className="flex min-h-14 shrink-0 compact:hidden items-center gap-3 border-b border-border/60 bg-background/95 px-3 sm:min-h-12 sm:px-4"
      data-testid="chat-context-bar"
    >
      <h2
        className="min-w-0 flex-1 truncate text-sm font-semibold tracking-tight text-foreground"
        title={title}
      >
        {title}
      </h2>
      <ExportConversationButton
        disabled={exportDisabled}
        messages={messages}
        title={title}
      />
      <ShareConversationButton
        conversationId={conversationId}
        sharing={sharing}
      />
    </section>
  );
};
