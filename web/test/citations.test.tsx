import { fireEvent, render, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import type { MyUIMessage, RetrievedSource } from '@/lib/api-types';

import { AssistantMessage } from '@/components/chat/message';
import { withSourceList } from '@/lib/source-groups';
import { parseProtocolV2 } from '@/lib/sse';

const capture = vi.hoisted(() =>
  vi.fn<(event: string, properties?: Record<string, unknown>) => void>(),
);
vi.mock('@/lib/analytics', () => ({ analytics: { capture } }));

const FEES = 'Школарина за редовни студенти';
const RULES = 'Правилник за прв циклус';

const numbered: RetrievedSource[] = [
  { id: 'q1', kind: 'faq', ref: 1, title: FEES },
  { id: 'c1', kind: 'chunk', ref: 2, section: 'Член 12', title: RULES },
  { id: 'c2', kind: 'chunk', ref: 2, section: 'Член 14', title: RULES },
];

const answer = (
  text: string,
  sources: readonly RetrievedSource[],
): MyUIMessage => ({
  id: 'a1',
  metadata: { sources },
  parts: [{ text, type: 'text' }],
  role: 'assistant',
});

describe('inline citations', () => {
  beforeEach(() => {
    capture.mockClear();
  });

  it('turns [N] markers into chips for the numbered sources', () => {
    render(
      <AssistantMessage
        message={answer(
          'Изнесува 200 евра [1]. Важи и за вонредни [2][9].',
          numbered,
        )}
      />,
    );

    const chips = screen.getAllByTestId('citation');

    expect(chips.map((chip) => chip.dataset['number'])).toStrictEqual([
      '1',
      '2',
    ]);
    // Exported table cells take the text, which must not hold the number.
    expect(chips[0]).toBeEmptyDOMElement();
    expect(chips[0]).toHaveAccessibleName(`Извор 1: ${FEES}`);
    // A number the panel cannot show is dropped rather than left dangling.
    expect(screen.getByTestId('answer-text')).not.toHaveTextContent('[9]');
  });

  it('previews the source, then opens all with its card highlighted', () => {
    render(<AssistantMessage message={answer('Член 12 [2].', numbered)} />);

    fireEvent.click(screen.getByTestId('citation'));

    const preview = screen.getByRole('dialog', { name: 'Извор 1' });

    expect(preview).toHaveTextContent(RULES);
    expect(preview).toHaveTextContent('Член 12 · Член 14');
    expect(screen.queryByTestId('source-panel')).not.toBeInTheDocument();

    fireEvent.click(
      within(preview).getByRole('button', { name: 'Прикажи ги сите извори' }),
    );

    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

    const panel = screen.getByTestId('source-panel');
    const card = within(panel).getByTestId('source-document');

    // The first source the answer cites is numbered 1.
    expect(card).toHaveAttribute('data-ref', '1');
    expect(card).toHaveClass('ring-inset', 'border-primary/70');
    expect(
      screen.getByRole('button', { name: 'Сокриј извори' }),
    ).toHaveAttribute('aria-expanded', 'true');
  });

  it.each([
    ['А [1]. Б [1].', ['1'], 'А. Б .'],
    ['А [1], б **в [1]** г [2].', ['1', '2'], 'А, б в  г .'],
    ['А [1]. Б [2]. В [1].', ['1', '2', '1'], 'А . Б . В .'],
    ['А [1]. Б [1][2].', ['1', '1', '2'], 'А . Б .'],
    ['Од [1]**јуни** [1].', ['1'], 'Од јуни .'],
    ['А [1].\n\nБ [1].', ['1', '1'], 'А .Б .'],
  ])('cites a repeated source once a paragraph: %s', (text, refs, shown) => {
    render(<AssistantMessage message={answer(text, numbered)} />);

    expect(
      screen.getAllByTestId('citation').map((chip) => chip.dataset['number']),
    ).toStrictEqual(refs);
    expect(screen.getByTestId('answer-text').textContent.trim()).toBe(shown);
  });

  it('keeps the literal text when the sources carry no numbers', () => {
    render(
      <AssistantMessage
        message={answer('Види [1].', [{ id: 'q1', kind: 'faq', title: FEES }])}
      />,
    );

    expect(screen.queryByTestId('citation')).not.toBeInTheDocument();
    expect(screen.getByTestId('answer-text')).toHaveTextContent('Види [1].');
  });

  it('keeps repeated literal numbers when the sources carry none', () => {
    render(
      <AssistantMessage
        message={answer('Види [1]. И [1].', [
          { id: 'q1', kind: 'faq', title: FEES },
        ])}
      />,
    );

    expect(screen.getByTestId('answer-text')).toHaveTextContent(
      'Види [1]. И [1].',
    );
  });

  it('leaves brackets inside code alone', () => {
    render(
      <AssistantMessage
        message={answer('Пиши `items[1]` во кодот.', numbered)}
      />,
    );

    expect(screen.queryByTestId('citation')).not.toBeInTheDocument();
    expect(screen.getByText('items[1]')).toBeInTheDocument();
  });

  it('reads the citation number from the sources event', async () => {
    const frame = `event: sources
data: ${JSON.stringify({
      sources: [
        { id: 'q1', kind: 'faq', ref: 3, title: FEES },
        { id: 'q2', kind: 'faq', ref: -1, title: 'Друго' },
      ],
    })}

`;
    const events = await Array.fromAsync(
      parseProtocolV2({
        async *[Symbol.asyncIterator]() {
          yield await frame;
        },
      }),
    );

    expect(events).toStrictEqual([
      {
        sources: [
          { id: 'q1', kind: 'faq', ref: 3, title: FEES },
          { id: 'q2', kind: 'faq', title: 'Друго' },
        ],
        type: 'sources',
      },
    ]);
  });

  it('numbers the copied source list by citation', () => {
    expect(
      withSourceList(
        'Одговор [2][1].',
        [numbered[1], numbered[0]].filter((source) => source !== undefined),
        'Извори',
      ),
    ).toBe(`Одговор [2][1].\n\nИзвори:\n[1] ${FEES}\n[2] ${RULES}`);
  });

  it('records citation clicks and opening the sources, not closing them', () => {
    render(<AssistantMessage message={answer('Член 12 [2].', numbered)} />);

    fireEvent.click(screen.getByTestId('citation'));
    fireEvent.click(screen.getByTestId('message-sources'));
    fireEvent.click(screen.getByTestId('message-sources'));

    expect(capture.mock.calls.map(([event]) => event)).toStrictEqual([
      'citation_clicked',
      'sources_opened',
    ]);
    expect(capture).toHaveBeenCalledWith('citation_clicked', {
      /* eslint-disable camelcase -- PostHog event properties are snake_case. */
      citation_ref: 1,
      source_count: 3,
      /* eslint-enable camelcase -- end of PostHog snake_case properties. */
    });
  });
});
