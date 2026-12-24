import { act, renderHook } from '@testing-library/react';
import { afterEach, expect, test, vi } from 'vitest';

import { useDocumentTitle } from '@/lib/use-document-title';

const TITLE = 'Школарина';
const READY = '✓ Одговорот е готов';

const showTab = (visible: boolean) => {
  vi.spyOn(document, 'hidden', 'get').mockReturnValue(!visible);
  act(() => {
    document.dispatchEvent(new Event('visibilitychange'));
  });
};

const answer = (failed = false) => {
  const { rerender } = renderHook(useDocumentTitle, {
    initialProps: { failed: false, status: 'streaming', title: TITLE },
  });
  rerender({ failed, status: 'ready', title: TITLE });
  return rerender;
};

afterEach(() => {
  vi.restoreAllMocks();
});

test('says the answer is ready until the tab is opened', () => {
  showTab(false);
  const rerender = answer();

  expect(document.title).toBe(READY);

  // The conversation gets its name after the first answer.
  rerender({ failed: false, status: 'ready', title: 'Ново име' });

  expect(document.title).toBe(READY);

  showTab(true);

  expect(document.title).toBe('Ново име');
});

test('keeps the title when the tab is open or the answer failed', () => {
  showTab(true);
  answer();

  expect(document.title).toBe(TITLE);

  showTab(false);
  answer(true);

  expect(document.title).toBe(TITLE);
});

test('waits for an answer that finished while the connection was down', () => {
  showTab(false);
  const { rerender } = renderHook(useDocumentTitle, {
    initialProps: { failed: false, status: 'streaming', title: TITLE },
  });
  rerender({ failed: false, status: 'error', title: TITLE });

  expect(document.title).toBe(TITLE);

  rerender({ failed: false, status: 'ready', title: TITLE });

  expect(document.title).toBe(READY);
});
