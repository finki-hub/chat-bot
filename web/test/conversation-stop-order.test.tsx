import { act, renderHook, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage } from '@/lib/api-types';

import { useUiStore } from '@/lib/ui-store';
import { useConversations } from '@/lib/use-conversations';

const chatState = { status: 'streaming' };
const localStop = vi.fn<() => Promise<void> | void>();
const stopChatStream =
  vi.fn<(id: string, snapshot?: unknown) => Promise<void>>();

vi.mock('@ai-sdk/react', () => ({
  useChat: () => ({
    messages: [] as MyUIMessage[],
    regenerate: () => Promise.resolve(),
    sendMessage: () => Promise.resolve(),
    setMessages: () => null,
    status: chatState.status,
    stop: localStop,
  }),
}));

vi.mock('@/lib/analytics', () => ({
  analytics: { capture: () => null },
}));

vi.mock('@/lib/transport', () => ({
  buildChatTransport: () => ({}),
  deleteChatConversation: () => Promise.resolve(),
  saveChatConversation: () => Promise.resolve(),
  stopChatStream: (id: string, snapshot?: unknown) =>
    stopChatStream(id, snapshot),
}));

vi.mock('@/lib/use-conversation-hydration', () => ({
  useConversationHydration: () => ({
    hydratingConversation: false,
    retryHydration: vi.fn<() => void>(),
  }),
}));

vi.mock('@/lib/use-models', () => ({
  useModels: () => ({
    models: [],
    refetch: () => Promise.resolve(),
  }),
}));

vi.mock('@/lib/use-conversation-list', () => ({
  useConversationList: () => ({
    conversations: [],
    refreshConversations: () => Promise.resolve(),
  }),
}));

describe('conversation stop order', () => {
  beforeEach(() => {
    chatState.status = 'streaming';
    localStop.mockReset();
    stopChatStream.mockReset();
    stopChatStream.mockResolvedValue();
    useUiStore.setState({ activeConversationId: 'conv-a', model: 'model-a' });
  });

  it('waits for local stop before selecting another streaming conversation', async () => {
    const { promise: localStopReleased, resolve: resolveLocalStop } =
      Promise.withResolvers<undefined>();
    localStop.mockReturnValue(localStopReleased);
    const { result } = renderHook(() => useConversations('model-a'));

    act(() => {
      result.current.onSelect('conv-b');
    });

    expect(useUiStore.getState().activeConversationId).toBe('conv-a');

    resolveLocalStop(undefined);

    await waitFor(() => {
      expect(useUiStore.getState().activeConversationId).toBe('conv-b');
    });
  });
});
