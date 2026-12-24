import { renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useUiStore } from '@/lib/ui-store';
import { useConversationVisits } from '@/lib/use-conversation-visits';

const HOUR_MS = 60 * 60 * 1_000;

const visit = (status: string) => {
  renderHook(() => {
    useConversationVisits({
      onNewChat: vi.fn<() => void>(),
      onSelect: vi.fn<(id: string) => void>(),
      status,
    });
  });
};

const hide = (): void => {
  vi.spyOn(document, 'visibilityState', 'get').mockReturnValue('hidden');
  document.dispatchEvent(new Event('visibilitychange'));
};

const activeId = () => useUiStore.getState().activeConversationId;

describe('useConversationVisits', () => {
  beforeEach(() => {
    vi.useFakeTimers();
    useUiStore.setState({ activeConversationId: 'a' });
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it.each(['ready', 'error'])('starts anew after a break when %s', (status) => {
    visit(status);
    dispatchEvent(new Event('blur'));
    vi.advanceTimersByTime(4 * HOUR_MS);
    // The window, unused since then, is minimised before the return.
    hide();
    dispatchEvent(new Event('focus'));

    expect(activeId()).toBeNull();
    expect(useUiStore.getState().resumableConversationId).toBe('a');
  });

  it('keeps the conversation after a short break or while answering', () => {
    visit('streaming');
    dispatchEvent(new Event('blur'));
    vi.advanceTimersByTime(4 * HOUR_MS);
    dispatchEvent(new Event('focus'));

    expect(activeId()).toBe('a');

    visit('ready');
    dispatchEvent(new Event('blur'));
    vi.advanceTimersByTime(HOUR_MS);
    dispatchEvent(new Event('focus'));

    expect(activeId()).toBe('a');
  });
});
