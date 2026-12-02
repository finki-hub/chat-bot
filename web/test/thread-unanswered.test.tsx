import { fireEvent, render, screen } from '@testing-library/react';
import { beforeAll, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage } from '@/lib/api-types';

import { Thread } from '@/components/chat/thread';
import { ResizeObserverStub } from '@/test/helpers/dom-stubs';

const NOTICE = 'Одговорот не е завршен.';
const RETRY_LABEL = 'Обиди се повторно';

const question: MyUIMessage = {
  id: 'question',
  metadata: {},
  parts: [{ text: 'Прашање', type: 'text' }],
  role: 'user',
};

const blankAnswer: MyUIMessage = {
  id: 'blank-answer',
  metadata: {},
  parts: [],
  role: 'assistant',
};

const answer: MyUIMessage = {
  id: 'answer',
  metadata: {},
  parts: [{ text: 'Одговор', type: 'text' }],
  role: 'assistant',
};

beforeAll(() => {
  vi.stubGlobal('ResizeObserver', ResizeObserverStub);
});

describe('Thread unanswered question', () => {
  it.each([
    ['a question with no answer', [question]],
    ['a stopped answer with no content', [question, blankAnswer]],
  ])('offers a retry for %s', (_name, messages) => {
    const onRetry = vi.fn<() => void>();
    render(
      <Thread
        messages={messages}
        onRetry={onRetry}
        status="ready"
      />,
    );

    expect(screen.getByText(NOTICE)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: RETRY_LABEL }));

    expect(onRetry).toHaveBeenCalledOnce();
  });

  it('shows no blank answer bubble under the notice', () => {
    const { container } = render(
      <Thread
        messages={[question, blankAnswer]}
        status="ready"
      />,
    );

    expect(
      container.querySelector('[data-message-id="blank-answer"]'),
    ).toBeNull();
  });

  it('shows the notice without a button when retry is unavailable', () => {
    render(
      <Thread
        messages={[question]}
        status="ready"
      />,
    );

    expect(screen.getByText(NOTICE)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: RETRY_LABEL })).toBeNull();
  });

  it.each([
    ['an answered question', { messages: [question, answer] }],
    ['a streaming answer', { messages: [question], status: 'submitted' }],
    ['a loading conversation', { hydrating: true, messages: [question] }],
    [
      'a live status',
      {
        activeStatus: { label: 'Пребарувам', tool: 'search_documents' },
        messages: [question, blankAnswer],
      },
    ],
    [
      'an error notice',
      {
        activeError: { code: 'network', message: 'failed' },
        messages: [question],
      },
    ],
    [
      'a stored error answer',
      {
        messages: [
          question,
          {
            ...blankAnswer,
            metadata: { error: { code: 'no_answer', message: 'none' } },
          },
        ],
      },
    ],
  ] as const)('stays hidden for %s', (_name, props) => {
    render(
      <Thread
        onRetry={vi.fn<() => void>()}
        status="ready"
        {...props}
        messages={[...props.messages]}
      />,
    );

    expect(screen.queryByText(NOTICE)).toBeNull();
  });
});
