'use client';

import { Download } from 'lucide-react';

import type { MyUIMessage } from '@/lib/api-types';

import { IconButton } from '@/components/ui/icon-controls';
import { exportConversation } from '@/lib/conversation-export';
import { useT } from '@/lib/use-language';

type ExportConversationButtonProps = {
  readonly disabled?: boolean;
  readonly messages: readonly MyUIMessage[];
  readonly title: string;
};

export const ExportConversationButton = ({
  disabled = false,
  messages,
  title,
}: ExportConversationButtonProps) => {
  const t = useT();

  return (
    <IconButton
      aria-label={t('header.export')}
      disabled={disabled || messages.length === 0}
      onClick={() => {
        exportConversation(t, title, messages);
      }}
      title={t('header.export')}
    >
      <Download
        aria-hidden="true"
        className="h-5 w-5"
      />
    </IconButton>
  );
};
