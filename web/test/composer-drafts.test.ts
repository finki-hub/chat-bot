import { act, renderHook } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { clearDrafts, hasDraft, useDraft } from '@/lib/composer-drafts';

const openDraft = (id: null | string) =>
  renderHook(({ current }) => useDraft(current), {
    initialProps: { current: id },
  });

describe('composer drafts', () => {
  it('keeps unsent text per conversation and across a reload', () => {
    const first = openDraft('a');
    act(() => {
      first.result.current[1]('Недовршено прашање');
    });
    first.rerender({ current: null });

    expect(first.result.current[0]).toBe('');

    first.rerender({ current: 'a' });

    expect(first.result.current[0]).toBe('Недовршено прашање');

    first.unmount();

    expect(openDraft('a').result.current[0]).toBe('Недовршено прашање');
    expect(hasDraft('a')).toBe(true);
    expect(hasDraft(null)).toBe(false);
  });

  it('forgets sent text and every draft on sign-out', () => {
    const { result } = openDraft(null);
    act(() => {
      result.current[1]('Прашање');
    });
    act(() => {
      result.current[1]('');
    });

    expect(hasDraft(null)).toBe(false);

    act(() => {
      result.current[1]('Друго');
    });
    clearDrafts();

    expect(hasDraft(null)).toBe(false);
  });

  it('ignores broken stored drafts', () => {
    sessionStorage.setItem('finkiHub.drafts', '{');

    expect(openDraft('a').result.current[0]).toBe('');
  });
});
