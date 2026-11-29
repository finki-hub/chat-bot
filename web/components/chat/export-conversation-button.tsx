'use client';

import { Download } from 'lucide-react';
import { posthog } from 'posthog-js';

import type { MyUIMessage } from '@/lib/api-types';

import { IconButton } from '@/components/ui/icon-controls';
import { downloadConversation } from '@/lib/conversation-export';
import { t } from '@/lib/i18n';

type ExportConversationButtonProps = {
  readonly disabled?: boolean;
  readonly messages: readonly MyUIMessage[];
  readonly title: string;
};

export const ExportConversationButton = ({
  disabled = false,
  messages,
  title,
}: ExportConversationButtonProps) => (
  <IconButton
    aria-label={t('header.export')}
    disabled={disabled || messages.length === 0}
    onClick={() => {
      downloadConversation(title, messages);
      /* eslint-disable camelcase -- PostHog event properties are snake_case. */
      posthog.capture('conversation_exported', {
        message_count: messages.length,
      });
      /* eslint-enable camelcase -- end of PostHog snake_case properties. */
    }}
    title={t('header.export')}
  >
    <Download
      aria-hidden="true"
      className="h-5 w-5"
    />
  </IconButton>
);
