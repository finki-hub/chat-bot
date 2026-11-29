import type { MyUIMessage } from '@/lib/api-types';

export type ActiveConversationStream = {
  readonly id: string;
  readonly replacementMessageId: null | string;
};

export type ChatConversationHistory = {
  readonly conversation: ConversationRow & {
    readonly activeStream: ActiveConversationStream | null;
  };
  readonly messages: readonly MyUIMessage[];
};

export type ChatSearchMessage = {
  readonly createdAt: string;
  readonly id: string;
  readonly role: 'assistant' | 'user';
};

export type ChatSearchResult = {
  readonly conversationId: string;
  readonly conversationTitle: null | string;
  readonly conversationUpdatedAt: string;
  readonly message: ChatSearchMessage | null;
  readonly snippet: null | string;
};

export type ConversationRow = {
  readonly id: string;
  readonly model: null | string;
  readonly pinned?: boolean;
  readonly title: string;
  // A new chat whose title is still being generated; `title` is a placeholder.
  readonly titlePending?: boolean;
  // Last activity (ISO); missing for a conversation not yet saved.
  readonly updatedAt?: string;
};
