import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { AnswerMarkdown } from '@/components/chat/answer-markdown';

const widths = () =>
  screen.queryAllByTestId('year-bar').map((bar) => bar.style.width);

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

describe('tables of yearly numbers', () => {
  const YEARS = [
    '| Година | Студенти |',
    '| --- | ---: |',
    '| 2025/26 | 705 |',
    '| 2024/25 | 774 [2] |',
    '| 2022/23 | **1.410** |',
    '| 2019/20* | 0 |',
  ];

  it('draw a bar beside each number, as a share of the largest', async () => {
    render(<AnswerMarkdown>{YEARS.join('\n')}</AnswerMarkdown>);

    await expect(screen.findAllByTestId('year-bar')).resolves.toHaveLength(4);
    expect(
      widths().map((width) => Math.round(Number.parseFloat(width))),
    ).toStrictEqual([50, 55, 100, 0]);
    expect(screen.getByRole('cell', { name: '705' })).toBeInTheDocument();
  });

  it('keep a source cited after the last cell', async () => {
    const rows = [...YEARS, '| 2018/19 | 998 | (**[1]**), [3] | |'];
    render(<AnswerMarkdown>{rows.join('\n')}</AnswerMarkdown>);

    await expect(screen.findAllByTestId('year-bar')).resolves.toHaveLength(5);
    expect(
      screen.getByRole('cell', { name: '998 [1][3]' }),
    ).toBeInTheDocument();
  });

  it('wait until the answer is finished', async () => {
    const text = YEARS.join('\n');
    const { rerender } = render(
      <AnswerMarkdown isAnimating>{text}</AnswerMarkdown>,
    );

    await expect(screen.findByRole('table')).resolves.toBeInTheDocument();
    expect(widths()).toStrictEqual([]);

    rerender(<AnswerMarkdown isAnimating={false}>{text}</AnswerMarkdown>);

    await expect(screen.findAllByTestId('year-bar')).resolves.toHaveLength(4);
  });

  it.each([
    ['too few years', YEARS.slice(0, 5)],
    ['a number that can be read two ways', [...YEARS, '| 2018/19 | 1,410 |']],
    [
      'years as the values',
      [
        ...YEARS.slice(0, 2),
        '| 2021 | 2018 |',
        '| 2022 | 2018 |',
        '| 2023 | 2023 |',
        '| 2024 | 2023 |',
      ],
    ],
    ['a value that is not a number', [...YEARS, '| 2018/19 | нема |']],
    [
      'rows that are not years',
      [
        ...YEARS.slice(0, 2),
        '| КН | 1 |',
        '| КИ | 2 |',
        '| СИИС | 3 |',
        '| ПИТ | 4 |',
      ],
    ],
    [
      'more columns',
      YEARS.map((row, index) => `${row} ${index === 1 ? '---' : '5'} |`),
    ],
  ])('stay plain with %s', async (_reason, rows) => {
    render(<AnswerMarkdown>{rows.join('\n')}</AnswerMarkdown>);

    await expect(screen.findByRole('table')).resolves.toBeInTheDocument();
    expect(widths()).toStrictEqual([]);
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
    expect(container).toHaveTextContent('Пред слика по');
  });
});
