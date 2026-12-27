import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { denars } from '@/lib/denars';
import { translators } from '@/lib/i18n';
import {
  parseWidget,
  type PaymentsWidget,
  selectPayments,
} from '@/lib/widgets';

const t = translators.mk;

const FREEZE = 'Мирување на студиите';
const FREEZE_ANSWER = 'Мирувањето на студиите чини 2.000 денари.';
const PRICE = /ден\.$/u;
const OTHER = 'Друга уплата кон ФИНКИ';
const WITHDRAWAL = 'Испишување';
const PAYEE = 'Трезор на Министерството за финансии, 100000000063095';

const payments: PaymentsWidget = {
  items: [
    {
      account: 'ФИНКИ: 160016170078813',
      amount: 2_000,
      programme: '41',
      purposeCode: 'STDY',
      revenueCode: '723012',
      title: FREEZE,
      url: 'https://payments.finki-hub.com/study-freeze/',
      variants: [
        { amount: 2_000, label: 'Мирување' },
        { amount: 2_000, label: 'Продолжување по мирување' },
      ],
    },
    {
      amount: 750,
      revenueCode: '723012',
      title: 'ИКСА',
      url: 'https://payments.finki-hub.com/iksa/',
      when: 'секој семестар',
    },
    {
      amount: 300,
      revenueCode: '723012',
      title: 'Индекс',
      url: 'https://payments.finki-hub.com/index/',
    },
  ],
  payee: PAYEE,
  type: 'payments',
};

const PAPERS = {
  amount: 6_200,
  revenueCode: '723019',
  title: 'Документи по дипломирање',
  url: 'https://payments.finki-hub.com/graduation/',
};
const INDEX = {
  amount: 300,
  revenueCode: '723019',
  title: 'Индекс',
  url: 'https://payments.finki-hub.com/index/',
};

const CREDITS_NOTE = 'Се пресметува од бројот на кредити.';

describe('payment cards', () => {
  it('writes amounts the Macedonian way', () => {
    expect(denars(t, 2_000)).toBe('2.000 ден.');
    expect(denars(t, 750)).toBe('750 ден.');
    expect(denars(t, 1_234_567.5)).toBe('1.234.567,50 ден.');
  });

  it('keeps only checked fees and their order pages', () => {
    const widget = parseWidget({
      ...payments,
      items: [
        ...payments.items,
        {
          revenueCode: '723012',
          title: 'Лажна',
          url: 'https://evil.example/fee/',
        },
        {
          revenueCode: '<b>',
          title: 'Лоша шифра',
          url: 'https://payments.finki-hub.com/x/',
        },
      ],
    });

    expect(
      widget?.type === 'payments' && widget.items.map((item) => item.title),
    ).toStrictEqual([FREEZE, 'ИКСА', 'Индекс']);
  });

  it('shows the fees the answer names, however it inflects them', () => {
    const widget = parseWidget(payments);
    const shown = (answer: string) =>
      selectPayments(widget === null ? [] : [widget], answer).map(
        (payment) => payment.title,
      );

    expect(
      shown('За мирувањето на студиите плаќате 2.000 денари, а ИКСА е 750.'),
    ).toStrictEqual([FREEZE, 'ИКСА']);
    expect(shown('Дупликат на индексот чини 300 денари.')).toStrictEqual([
      'Индекс',
    ]);
    expect(shown('Партиципацијата зависи од кредитите.')).toStrictEqual([]);
  });

  it('draws the amount, the accounts and the order button', () => {
    render(
      <ChatWidgets
        answer={FREEZE_ANSWER}
        widgets={[payments]}
      />,
    );

    const card = screen.getByRole('listitem', { name: FREEZE });

    expect(card).toHaveTextContent('2.000 ден.');
    expect(card).toHaveTextContent('Продолжување по мирување');
    expect(card).toHaveTextContent(PAYEE);
    expect(card).toHaveTextContent('160016170078813');
    expect(card).toHaveTextContent('723012');
    expect(
      within(card).getByRole('link', { name: 'Пополни уплатница' }),
    ).toHaveAttribute('href', 'https://payments.finki-hub.com/study-freeze/');
  });

  it('starts with the variant the answer talks about', () => {
    render(
      <ChatWidgets
        answer="Испишувањето чини 3.000 денари."
        widgets={[
          {
            ...payments,
            items: [
              {
                revenueCode: '723019',
                title: OTHER,
                url: 'https://payments.finki-hub.com/other/',
                variants: [
                  { label: 'Внесете сами' },
                  { amount: 2_000, label: 'Комисиско полагање испит' },
                  {
                    amount: 3_000,
                    label: WITHDRAWAL,
                    url: 'https://payments.finki-hub.com/other/?choice=withdrawal',
                  },
                  { amount: 1_500, label: 'Промена на изборен предмет' },
                ],
              },
            ],
          },
        ]}
      />,
    );

    const card = screen.getByRole('listitem', {
      name: OTHER,
    });
    const labels = () =>
      within(within(card).getByRole('list'))
        .getAllByRole('listitem')
        .map((item) => item.firstChild?.textContent);

    expect(labels()).toStrictEqual([WITHDRAWAL]);
    expect(
      within(card).getByRole('link', { name: 'Пополни уплатница' }),
    ).toHaveAttribute(
      'href',
      'https://payments.finki-hub.com/other/?choice=withdrawal',
    );

    fireEvent.click(
      within(card).getByRole('button', { name: 'Прикажи ги сите (3)' }),
    );

    expect(labels()).toStrictEqual([
      WITHDRAWAL,
      'Комисиско полагање испит',
      'Промена на изборен предмет',
    ]);
  });

  it('finds a variant by its amount when the answer words it another way', () => {
    const shown = selectPayments(
      [
        {
          ...payments,
          items: [
            {
              revenueCode: '723019',
              title: OTHER,
              url: 'https://payments.finki-hub.com/other/',
              variants: [
                { amount: 3_000, label: WITHDRAWAL },
                { amount: 2_000, label: 'Комисиско полагање испит' },
                { amount: 1_000, label: 'Промена на тема' },
              ],
            },
          ],
        },
      ],
      'Комисискиот испит чини 2.000 денари, а испишувањето 3000. Вкупно 1.000.000.',
    );

    expect(shown[0]?.named).toStrictEqual([
      WITHDRAWAL,
      'Комисиско полагање испит',
    ]);
  });

  it.each([
    ['Ако го изгубите индексот, се плаќа 1.500 денари.', ''],
    ['Дупликат индекс чини 1.500 денари.', '?choice=duplicate'],
    ['Индекс-продолжение чини 300 денари.', '?choice=extension'],
    ['Дупликат индекс е 1.500, а индекс-продолжение 300 денари.', ''],
    ['Дупликат индекс се бара во рок од 300 дена.', '?choice=duplicate'],
    ['Дупликат индекс чини **1.500** ден.', '?choice=duplicate'],
    ['Дупликат индекс чини 300 или 1.500 денари.', ''],
  ])(
    'opens the order on a variant only when it is clear: %s',
    (answer, query) => {
      const url = 'https://payments.finki-hub.com/index/';
      const [shown] = selectPayments(
        [
          {
            ...payments,
            items: [
              {
                amount: 300,
                revenueCode: '723019',
                title: 'Индекс',
                url,
                variants: [
                  {
                    amount: 300,
                    label: 'Индекс-продолжение',
                    url: `${url}?choice=extension`,
                  },
                  {
                    amount: 1_500,
                    label: 'Дупликат индекс',
                    url: `${url}?choice=duplicate`,
                  },
                ],
              },
            ],
          },
        ],
        answer,
      );

      expect(shown?.orderUrl).toBe(`${url}${query}`);
    },
  );

  it('never chooses a variant that any mention of the fee names', () => {
    const url = 'https://payments.finki-hub.com/study-freeze/';
    const [shown] = selectPayments(
      [
        {
          ...payments,
          items: [
            {
              amount: 2_000,
              revenueCode: '723019',
              title: 'Мирување на студиите',
              url,
              variants: [
                {
                  amount: 2_000,
                  label: 'Мирување',
                  url: `${url}?choice=freeze`,
                },
                {
                  amount: 2_000,
                  label: 'Продолжување по мирување',
                  url: `${url}?choice=resume`,
                },
              ],
            },
          ],
        },
      ],
      // No price: both variants cost the same, so one would name them both.
      'При враќање на студиите по мирување се плаќа такса.',
    );

    expect(shown?.orderUrl).toBe(url);
  });

  it.each([
    // Words spread over the answer, together, and beside the price.
    [PAPERS, '- оригинал диплома;\n- препораки и други документи.', 0],
    [PAPERS, 'По дипломирањето се подигаат документите.', 1],
    [PAPERS, 'По дипломирањето следи такса.\nДокументите се 6.200 денари.', 1],
    // An everyday word, and the same word beside a price.
    [INDEX, 'Понеси индекс и две фотографии.', 0],
    [INDEX, 'Оцената се запишува во индекс, на платформата во 215.', 0],
    [INDEX, 'Се купува нов индекс.\nТоа е 300 денари.', 1],
    [INDEX, '| Индекс | 300 |', 1],
    [INDEX, 'Нов индекс: 300 ден.', 1],
    [INDEX, 'Треба 300 ден. за индекс.', 1],
    [INDEX, 'Таксата е 300 ден. Понеси индекс.', 0],
    [INDEX, 'Нов индекс чини 300 денари.', 1],
  ])('takes a fee as named only when it is: %#', (item, answer, count) => {
    expect(
      selectPayments([{ ...payments, items: [item] }], answer),
    ).toHaveLength(count);
  });

  it('lists several fees as rows that open', () => {
    const fees = [
      { amount: 1_000, title: 'Специфики на студиска програма' },
      { amount: 350, title: 'Е-УКИМ' },
      { amount: 750, title: 'ИКСА', when: 'зимски семестар' },
    ].map((item, index) => ({
      ...item,
      revenueCode: '723012',
      url: `https://payments.finki-hub.com/fee-${String(index)}/`,
    }));
    render(
      <ChatWidgets
        answer="Се плаќаат 1.000 денари за специфики на студиската програма, 350 денари за Е-УКИМ и 750 денари за ИКСА."
        widgets={[{ ...payments, items: fees }]}
      />,
    );
    const row = screen.getByRole('listitem', { name: 'ИКСА' });

    expect(within(row).getByText('750 ден.')).toBeVisible();
    expect(within(row).getByText('зимски семестар')).toBeVisible();
    expect(
      within(row).getByRole('link', { name: 'Пополни уплатница: ИКСА' }),
    ).toHaveAttribute('href', 'https://payments.finki-hub.com/fee-2/');
    expect(within(row).queryByText('723012')).toBeNull();

    fireEvent.click(within(row).getByRole('button', { expanded: false }));

    expect(within(row).getByText('723012')).toBeVisible();
    expect(screen.getAllByText('723012')).toHaveLength(1);
  });

  it('says in a row what its price depends on', () => {
    render(
      <ChatWidgets
        answer="Се плаќаат партиципација, ИКСА и 2.000 денари за продолжување."
        widgets={[
          {
            ...payments,
            items: [
              {
                amountNote: CREDITS_NOTE,
                revenueCode: '723012',
                title: 'Партиципација',
                url: 'https://payments.finki-hub.com/participation/',
              },
              {
                amount: 750,
                revenueCode: '723012',
                title: 'ИКСА',
                url: 'https://payments.finki-hub.com/iksa/',
              },
              {
                amount: 2_000,
                perItem: '200 ден. × Број на испити',
                revenueCode: '723012',
                title: 'Друго',
                url: 'https://payments.finki-hub.com/other/',
                variants: [
                  {
                    label: 'Продолжување',
                    url: 'https://payments.finki-hub.com/other/?choice=resume',
                  },
                ],
              },
            ],
          },
        ]}
      />,
    );

    expect(screen.getByText(CREDITS_NOTE)).toBeVisible();
    expect(screen.getByText('+ 200 ден. × Број на испити')).toBeVisible();
    // The order opens on it, so the closed row names it.
    expect(screen.getByText('Продолжување')).toBeVisible();
  });

  const participation = {
    amountNote: CREDITS_NOTE,
    revenueCode: '723012',
    title: 'Партиципација',
    url: 'https://payments.finki-hub.com/participation/',
    variants: [
      {
        amount: 55_350,
        label: 'Партиципација: Едногодишни магистерски студии',
        url: 'https://payments.finki-hub.com/participation/?choice=masters',
      },
      {
        amount: 38_438,
        label: 'Партиципација: Двогодишни магистерски студии',
        url: 'https://payments.finki-hub.com/participation/?choice=masters-two-year',
      },
    ],
  };

  it.each([
    [
      'both',
      'Партиципацијата за едногодишните студии е 900 евра (55.350 денари), а за двегодишните 625 евра (38.438 денари).',
      ['Едногодишни магистерски студии', 'Двогодишни магистерски студии'],
      'https://payments.finki-hub.com/participation/',
    ],
    [
      'one',
      'Партиципацијата за двегодишни магистерски студии е 38.438 денари.',
      ['Двогодишни магистерски студии'],
      'https://payments.finki-hub.com/participation/?choice=masters-two-year',
    ],
  ])(
    "shows the master's prices the answer names: %s",
    (_, answer, labels, orderUrl) => {
      const [shown] = selectPayments(
        [{ ...payments, items: [participation] }],
        answer,
      );

      expect(shown?.variants?.map(({ label }) => label)).toStrictEqual(labels);
      expect(shown?.named).toStrictEqual(labels);
      expect(shown?.amountNote).toBeUndefined();
      expect(shown?.orderUrl).toBe(orderUrl);
    },
  );

  it("leaves the master's prices out of other answers", () => {
    const [shown] = selectPayments(
      [{ ...payments, items: [participation] }],
      'Партиципацијата во државна квота е 6.150 денари за 30 кредити.',
    );

    expect(shown?.variants).toBeUndefined();
    expect(shown?.amountNote).toBe(CREDITS_NOTE);
    expect(shown?.orderUrl).toBe(participation.url);
    expect(
      selectPayments(
        [{ ...payments, items: [participation] }],
        'Двогодишните магистерски студии имаат 120 кредити.',
      ),
    ).toStrictEqual([]);
  });

  it("does not open the master's order when the answer covers a quota too", () => {
    const [shown] = selectPayments(
      [{ ...payments, items: [participation] }],
      'Во државна квота партиципацијата е 6.150 денари, а за двогодишни магистерски студии 38.438 денари.',
    );

    expect(shown?.variants).toHaveLength(1);
    expect(shown?.amountNote).toBe(CREDITS_NOTE);
    expect(shown?.orderUrl).toBe(participation.url);
  });

  const quotas = {
    amountNote: CREDITS_NOTE,
    creditPrices: [
      ['Државна квота', 205, 'state'],
      ['Кофинансирање', 410, 'cofinanced'],
      ['Стручни студии за програмирање', 615, 'ssp'],
    ].map(([label, price, id]) => ({
      label: String(label),
      price: Number(price),
      url: `https://payments.finki-hub.com/participation/?choice=${String(id)}`,
    })),
    revenueCode: '723012',
    title: 'Партиципација',
    url: 'https://payments.finki-hub.com/participation/',
  };

  it.each([
    [
      'За **30 кредити** во државна квота, партиципацијата е **6.150 денари**.',
      '?choice=state&credits=30',
    ],
    [
      'Партиципацијата со кофинансирање за 24 кредити е 9.840 ден.',
      '?choice=cofinanced&credits=24',
    ],
    // Two kinds of study, two amounts, master's studies, or no amount.
    [
      'За 30 кредити партиципацијата е 6.150 денари во државна квота, а со кофинансирање е двојно повеќе.',
      '',
    ],
    [
      'Во државна квота партиципацијата е 6.150 денари за 30 кредити и 7.380 денари за 36 кредити.',
      '',
    ],
    [
      'Во државна квота партиципацијата за 30 кредити е 6.150 денари, а за магистерски 900 евра.',
      '',
    ],
    ['Партиципацијата во државна квота е 205 денари по кредит.', ''],
    ['Во државна квота партиципацијата е 205 денари за 1 кредит.', ''],
    [
      'За 30 или 36 кредити во државна квота партиципацијата е 6.150 или 7.380 денари.',
      '',
    ],
    [
      'За 30 ECTS во државна квота партиципацијата е 6.150 денари.',
      '?choice=state&credits=30',
    ],
  ])('opens participation on the quota and credits: %s', (answer, query) => {
    const [shown] = selectPayments([{ ...payments, items: [quotas] }], answer);

    expect(shown?.orderUrl).toBe(`${quotas.url}${query}`);
    expect(shown?.amountNote).toBe(query === '' ? CREDITS_NOTE : undefined);
    expect(shown?.variants?.length ?? 0).toBe(query === '' ? 0 : 1);
  });

  it('knows a fee by the first part of its name next to its price', () => {
    const fee = {
      amount: 100,
      revenueCode: '723019',
      title: 'Електронско запишување и заверување на семестар',
      url: 'https://payments.finki-hub.com/semester-enrollment/',
    };
    const select = (answer: string) =>
      selectPayments([{ ...payments, items: [fee] }], answer).length;

    expect(select('Плаќаш 100 денари за електронско запишување.')).toBe(1);
    expect(select('Електронското запишување е во iKnow.')).toBe(0);
  });

  it('gives no overall price when the variants differ', () => {
    render(
      <ChatWidgets
        answer="Дупликат индекс чини 1.500 денари."
        widgets={[
          {
            ...payments,
            items: [
              {
                amount: 300,
                revenueCode: '723019',
                title: 'Индекс',
                url: 'https://payments.finki-hub.com/index/',
                variants: [
                  { amount: 300, label: 'Индекс-продолжение' },
                  { amount: 1_500, label: 'Дупликат индекс' },
                ],
              },
            ],
          },
        ]}
      />,
    );

    expect(
      screen.getAllByText(PRICE).map((price) => price.textContent),
    ).toStrictEqual(['1.500 ден.', '300 ден.']);
  });

  it('adds the price per item to the variants', () => {
    render(
      <ChatWidgets
        answer="Промената на студиска програма се плаќа."
        widgets={[
          {
            ...payments,
            items: [
              {
                amount: 2_000,
                perItem: '200 ден. × Број на признаени испити',
                revenueCode: '723019',
                title: 'Промена на студиска програма',
                url: 'https://payments.finki-hub.com/program-change/',
                variants: [
                  { amount: 2_000, label: 'Од иста акредитација' },
                  { amount: 3_000, label: 'Од понова акредитација' },
                ],
              },
            ],
          },
        ]}
      />,
    );

    expect(
      screen.getByText('+ 200 ден. × Број на признаени испити'),
    ).toBeVisible();
    expect(screen.getByText('2.000 ден.')).toBeVisible();
  });

  it('says when a copy did not work', async () => {
    vi.stubGlobal('navigator', {});

    try {
      render(
        <ChatWidgets
          answer={FREEZE_ANSWER}
          widgets={[payments]}
        />,
      );
      fireEvent.click(
        screen.getByRole('button', { name: 'Копирај: Приходна шифра' }),
      );

      await expect(
        screen.findByText('Копирањето не успеа'),
      ).resolves.toBeVisible();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('copies only what a payment form takes', async () => {
    const writeText = vi.fn<(text: string) => Promise<void>>(async () => {});
    vi.stubGlobal('navigator', { clipboard: { writeText } });

    try {
      render(
        <ChatWidgets
          answer={FREEZE_ANSWER}
          widgets={[payments]}
        />,
      );

      for (const [name, value] of [
        ['Примач', '100000000063095'],
        ['Сметка на корисникот', '160016170078813'],
        ['Приходна шифра', '723012'],
      ] as const) {
        fireEvent.click(
          screen.getByRole('button', { name: `Копирај: ${name}` }),
        );

        expect(writeText).toHaveBeenLastCalledWith(value);
      }

      await expect(screen.findAllByText('Копирано')).resolves.toHaveLength(3);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});
