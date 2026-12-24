import { renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { useUiStore } from '@/lib/ui-store';
import { useStartingConversation } from '@/lib/use-starting-conversation';

const STORAGE_KEY = 'finkiHub.lastUsedAt';
const HOUR_MS = 60 * 60 * 1_000;

const open = () => {
  renderHook(() => useStartingConversation());
  const { activeConversationId, resumableConversationId } =
    useUiStore.getState();
  return {
    active: activeConversationId,
    path: `${location.pathname}${location.search}`,
    resumable: resumableConversationId,
  };
};

const lastUsed = (hoursAgo: number, storage: Storage): void => {
  storage.setItem(STORAGE_KEY, String(Date.now() - hoursAgo * HOUR_MS));
};

describe('useStartingConversation', () => {
  beforeEach(() => {
    localStorage.clear();
    useUiStore.setState({
      activeConversationId: 'last',
      resumableConversationId: null,
    });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('continues the last conversation after a short break', () => {
    lastUsed(1, localStorage);

    expect(open()).toStrictEqual({
      active: 'last',
      path: '/?c=last',
      resumable: null,
    });
  });

  it('starts a new conversation after a long break and offers the last', () => {
    lastUsed(4, localStorage);

    expect(open()).toStrictEqual({
      active: null,
      path: '/',
      resumable: 'last',
    });
  });

  it('opens an addressed conversation in a new tab at any time', () => {
    lastUsed(48, localStorage);
    history.replaceState(null, '', '/?c=bookmarked');

    expect(open()).toStrictEqual({
      active: 'bookmarked',
      path: '/?c=bookmarked',
      resumable: null,
    });
  });

  it('opens a bookmark in a tab left long ago', () => {
    lastUsed(48, sessionStorage);
    history.replaceState(null, '', '/?c=bookmarked');
    vi.stubGlobal('performance', {
      getEntriesByType: () => [{ type: 'navigate' }],
      now: () => 0,
    });

    expect(open().active).toBe('bookmarked');
  });

  it('starts anew when a tab is restored after a long break', () => {
    lastUsed(4, sessionStorage);
    history.replaceState(null, '', '/?c=restored');

    expect(open()).toStrictEqual({
      active: null,
      path: '/',
      resumable: 'restored',
    });
  });

  it('keeps a conversation with unsent text', () => {
    lastUsed(4, localStorage);
    sessionStorage.setItem(
      'finkiHub.drafts',
      JSON.stringify({ last: 'Недовршено' }),
    );

    expect(open().active).toBe('last');
  });
});
