import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { AnswerMarkdown } from '@/components/chat/answer-markdown';

describe('tables in answers', () => {
  it('offers copying, downloading and full screen in Macedonian', async () => {
    render(
      <AnswerMarkdown>
        {'| Професор | Ден |\n| --- | --- |\n| Костадин Мишев | Среда |'}
      </AnswerMarkdown>,
    );

    for (const name of [
      'Копирај ја табелата',
      'Преземи ја табелата',
      'Прикажи на цел екран',
    ]) {
      await expect(
        screen.findByRole('button', { name }),
      ).resolves.toBeInTheDocument();
    }
  });
});

describe('images in answers', () => {
  it('are never loaded', () => {
    const { container } = render(
      <AnswerMarkdown>
        {'Пред ![слика](https://x.mk/a.png) <img src="https://x.mk/b.png"> по'}
      </AnswerMarkdown>,
    );

    expect(container.querySelector('img')).toBeNull();
    expect(container).toHaveTextContent('Пред');
    expect(container).toHaveTextContent('по');
  });
});
