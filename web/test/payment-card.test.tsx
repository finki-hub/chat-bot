import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { denars } from '@/lib/denars';
import {
  parseWidget,
  type PaymentsWidget,
  selectPayments,
} from '@/lib/widgets';

const PAYEE = 'Трезор на Министерството за финансии, 100000000063095';

const payments: PaymentsWidget = {
  items: [
    {
      account: 'ФИНКИ: 160016170078813',
      amount: 2_000,
      programme: '41',
      purposeCode: 'STDY',
      revenueCode: '723012',
      title: 'Мирување на студиите',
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

describe('payment cards', () => {
  it('writes amounts the Macedonian way', () => {
    expect(denars(2_000)).toBe('2.000 ден.');
    expect(denars(750)).toBe('750 ден.');
    expect(denars(1_234_567.5)).toBe('1.234.567,50 ден.');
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
    ).toStrictEqual(['Мирување на студиите', 'ИКСА', 'Индекс']);
  });

  it('shows the fees the answer names, however it inflects them', () => {
    const widget = parseWidget(payments);
    const shown = (answer: string) =>
      selectPayments(widget === null ? [] : [widget], answer).map(
        (payment) => payment.title,
      );

    expect(
      shown('За мирувањето на студиите плаќате 2.000 денари, а ИКСА е 750.'),
    ).toStrictEqual(['Мирување на студиите', 'ИКСА']);
    expect(shown('Дупликат на индексот чини 300 денари.')).toStrictEqual([
      'Индекс',
    ]);
    expect(shown('Партиципацијата зависи од кредитите.')).toStrictEqual([]);
  });

  it('draws the amount, the accounts and the order button', () => {
    render(
      <ChatWidgets
        answer="Мирувањето на студиите чини 2.000 денари."
        widgets={[payments]}
      />,
    );

    const card = screen.getByRole('listitem', { name: 'Мирување на студиите' });

    expect(card).toHaveTextContent('2.000 ден.');
    expect(card).toHaveTextContent('Продолжување по мирување');
    expect(card).toHaveTextContent(PAYEE);
    expect(card).toHaveTextContent('160016170078813');
    expect(card).toHaveTextContent('723012');
    expect(
      within(card).getByRole('link', { name: 'Пополни уплатница' }),
    ).toHaveAttribute('href', 'https://payments.finki-hub.com/study-freeze/');
  });
});
