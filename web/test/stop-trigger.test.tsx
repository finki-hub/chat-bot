import { act, renderHook } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import type * as Transport from '@/lib/transport';
import type { StopOrder, StopTrigger } from '@/lib/use-stop-chat';

import { useConversationManagement } from '@/lib/use-conversation-management';

vi.mock('@/lib/transport', async (importOriginal) => ({
  ...(await importOriginal<typeof Transport>()),
  clearChatConversations: () => Promise.resolve(),
  deleteChatConversation: () => Promise.resolve(),
}));

const ACTIVE_ID = 'conversation-a';

const setup = () => {
  const handleStop =
    vi.fn<(trigger: StopTrigger, order?: StopOrder) => Promise<void>>();
  handleStop.mockResolvedValue(undefined);
  const { result } = renderHook(() =>
    useConversationManagement({
      convoIdRef: { current: ACTIVE_ID },
      handleStop,
      model: 'model-a',
      preserveEmptyHydrationIdRef: { current: null },
      refreshConversations: () => Promise.resolve(),
      sendMessageRef: { current: () => Promise.resolve() },
      setActiveError: () => null,
      setActiveId: () => null,
      setMessages: () => null,
      status: 'streaming',
      titleNewChat: () => Promise.resolve(),
    }),
  );

  return { handleStop, result };
};

describe('automatic stop triggers', () => {
  it('reports which action stopped a streaming answer', async () => {
    const { handleStop, result } = setup();

    await act(async () => {
      result.current.handleNewChat();
      result.current.handleSelect('conversation-b');
      await result.current.handleDelete(ACTIVE_ID);
      await result.current.handleClearAll();
    });

    expect(handleStop.mock.calls).toStrictEqual([
      ['new_chat', 'local-first'],
      ['select', 'local-first'],
      ['delete'],
      ['clear_all'],
    ]);
  });
});
