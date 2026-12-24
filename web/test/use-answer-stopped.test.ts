import { act, renderHook } from '@testing-library/react';
import { expect, test } from 'vitest';

import { useAnswerStopped } from '@/lib/use-answer-stopped';

test('remembers a stopped answer until the next one starts', () => {
  const { rerender, result } = renderHook(
    ({ id, status }) => useAnswerStopped(id, status),
    { initialProps: { id: 'a', status: 'streaming' } },
  );
  const stopped = () => result.current[0];

  expect(stopped()).toBe(false);

  act(() => {
    result.current[1]();
  });

  expect(stopped()).toBe(true);

  // Leaving a conversation first ends its answer, then switches.
  rerender({ id: 'a', status: 'ready' });

  expect(stopped()).toBe(true);

  rerender({ id: 'b', status: 'streaming' });

  expect(stopped()).toBe(false);
});
