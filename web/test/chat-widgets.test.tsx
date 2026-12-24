import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import type { ChatWidget, TimetableEntry } from '@/lib/widgets';

import { ChatWidgets } from '@/components/chat/chat-widgets';

const lesson = (starts: string, course: string): TimetableEntry => ({
  course,
  day: 'Понеделник',
  ends: '23:00',
  kind: 'п',
  room: '203 (ТМФ)',
  staff: ['Марија Михова'],
  starts,
});

const timetable = (count: number): ChatWidget => ({
  end: '2027-01-15',
  entries: Array.from({ length: count }, (_, index) =>
    lesson(`${String(10 + index).padStart(2, '0')}:00`, `Предмет ${index + 1}`),
  ),
  start: '2026-10-10',
  type: 'timetable',
});

const announcements: ChatWidget = {
  board: 'работа и пракса',
  items: [
    {
      excerpt: 'Пракса во Скопје.',
      id: 1,
      published: '2026-11-12',
      title: 'Backend Developer Intern',
      url: 'https://finki.ukim.mk/?p=1',
    },
    {
      id: 2,
      published: '2026-11-13',
      title: 'Frontend Developer Intern',
      url: 'https://finki.ukim.mk/?p=2',
    },
  ],
  type: 'announcements',
};

describe('ChatWidgets', () => {
  it('renders nothing without usable widgets', () => {
    const { container } = render(
      <ChatWidgets
        answer=""
        widgets={[{ type: 'chart' } as unknown as ChatWidget]}
      />,
    );

    expect(container).toBeEmptyDOMElement();
  });

  it('shows announcement cards that open the announcement in a new tab', () => {
    render(
      <ChatWidgets
        answer="Има две пракси: https://finki.ukim.mk/?p=1 и https://finki.ukim.mk/?p=2"
        widgets={[announcements]}
      />,
    );

    const section = screen.getByRole('region', { name: 'Работа и пракса' });
    const [link] = within(section).getAllByRole('link');

    expect(link).toHaveAttribute('href', 'https://finki.ukim.mk/?p=1');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(link).toHaveTextContent('12.11.2026');
    expect(link).toHaveTextContent('Пракса во Скопје.');
  });

  it('shows no card for announcements the answer does not mention', () => {
    const { container } = render(
      <ChatWidgets
        answer="Рокот е до петок."
        widgets={[announcements]}
      />,
    );

    expect(container).toBeEmptyDOMElement();
  });

  it('lists classes by day with their room and staff', () => {
    render(
      <ChatWidgets
        answer=""
        widgets={[timetable(2)]}
      />,
    );

    const section = screen.getByRole('region', { name: 'Распоред на часови' });

    expect(section).toHaveTextContent('10.10.2026 – 15.01.2027');
    expect(section).toHaveTextContent('Понеделник');
    expect(section).toHaveTextContent('10:00–23:00Предмет 1Предавања');
    expect(section).toHaveTextContent('Просторија: 203 (ТМФ)');
    expect(
      within(section).getByRole('button', { name: 'Додај во календар' }),
    ).toBeInTheDocument();
  });

  it('names a teacher shared by every class once, above the classes', () => {
    const shared = {
      ...lesson('12:00', 'Веб'),
      staff: ['Марија Михова', 'Ристе Стојанов'],
    };
    render(
      <ChatWidgets
        answer=""
        widgets={[
          {
            entries: [lesson('08:00', 'ОС'), lesson('10:00', 'Мрежи'), shared],
            type: 'timetable',
          },
        ]}
      />,
    );
    const section = screen.getByRole('region', { name: 'Распоред на часови' });

    expect(
      within(section).getAllByText('Марија Михова', { exact: true }),
    ).toHaveLength(1);
    expect(
      within(section).getByText('Марија Михова, Ристе Стојанов'),
    ).toBeInTheDocument();
  });

  it('collapses long timetables until asked for all classes', async () => {
    const user = userEvent.setup();
    render(
      <ChatWidgets
        answer=""
        widgets={[timetable(10)]}
      />,
    );
    const section = screen.getByRole('region', { name: 'Распоред на часови' });

    expect(section).not.toHaveTextContent('Предмет 9');

    await user.click(
      within(section).getByRole('button', { name: 'Прикажи ги сите (10)' }),
    );

    expect(section).toHaveTextContent('Предмет 10');
    expect(
      within(section).getByRole('button', { name: 'Прикажи помалку' }),
    ).toHaveAttribute('aria-expanded', 'true');
  });

  it('offers no calendar file without semester dates', () => {
    render(
      <ChatWidgets
        answer=""
        widgets={[{ entries: [lesson('10:00', 'ОС')], type: 'timetable' }]}
      />,
    );

    expect(
      screen.queryByRole('button', { name: 'Додај во календар' }),
    ).not.toBeInTheDocument();
  });
});
