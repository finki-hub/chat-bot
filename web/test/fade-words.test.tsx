import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { AnswerMarkdown } from '@/components/chat/answer-markdown';

const words = (container: HTMLElement): Element[] => [
  ...container.querySelectorAll('fade-word'),
];

describe('fading words', () => {
  it('keeps the words of a written answer when it grows and ends', () => {
    const { container, rerender } = render(
      <AnswerMarkdown isAnimating>{'Плати **2.000 денари**'}</AnswerMarkdown>,
    );
    const [first, second] = words(container);

    expect(first).toHaveTextContent('Плати');
    expect(second).toHaveTextContent('2.000');

    rerender(
      <AnswerMarkdown isAnimating>
        {'Плати **2.000 денари** преку `iKnow`.'}
      </AnswerMarkdown>,
    );
    rerender(
      <AnswerMarkdown isAnimating={false}>
        {'Плати **2.000 денари** преку `iKnow`.'}
      </AnswerMarkdown>,
    );

    expect(words(container).slice(0, 2)).toStrictEqual([first, second]);
    expect(words(container)[0]).toBe(first);
    expect(container).toHaveTextContent('Плати 2.000 денари преку iKnow.');
    expect(screen.getByText('iKnow').closest('fade-word')).toBeNull();
  });

  it('leaves an answer opened later as plain text', () => {
    const { container } = render(
      <AnswerMarkdown isAnimating={false}>Плати 2.000 денари</AnswerMarkdown>,
    );

    expect(words(container)).toHaveLength(0);
  });
});
