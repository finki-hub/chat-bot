import { fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import * as calendar from '@/lib/calendar';
import { examsCalendar, examSessionsCalendar } from '@/lib/calendar';
import { translators } from '@/lib/i18n';
import { type ExamsWidget, parseWidget, selectExams } from '@/lib/widgets';

const SESSION = '2026/2027 Јануари';
const MATH = 'Математика 3';

const math = {
  buildings: ['ТМФ', 'Бараки'],
  date: '2027-01-20',
  ends: '15:00',
  rooms: '315, лаб. 138, Б1',
  session: SESSION,
  starts: '12:00',
  title: MATH,
};
const web = {
  date: '2027-01-20',
  session: SESSION,
  title: 'Веб програмирање',
};
const one: ExamsWidget = {
  course: MATH,
  items: [math],
  type: 'exams',
};
const all: ExamsWidget = { items: [web, math], type: 'exams' };
const at = (instant: string): number =>
  Temporal.Instant.from(instant).epochMilliseconds;

const EXAM_ID = /UID:exam-.+/u;

const programExam = (title: string, day: number, mandatory: boolean) => ({
  date: `2027-01-${String(day)}`,
  mandatory,
  session: SESSION,
  starts: '08:00',
  title,
});

describe('exam cards', () => {
  beforeEach(() => {
    vi.useFakeTimers({ now: at('2027-01-18T10:00:00Z') });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('keeps only checked exams', () => {
    expect(
      parseWidget({
        course: MATH,
        items: [
          math,
          { ...math, date: '20.01.2027' },
          { ...web, ends: '10:00', starts: '12:00' },
        ],
        type: 'exams',
      }),
    ).toStrictEqual({
      course: MATH,
      items: [math, { ...web, starts: '12:00' }],
      type: 'exams',
    });
    expect(parseWidget({ items: [], type: 'exams' })).toBeNull();
  });

  it('shows the exams the answer dates, and names when there are several courses', () => {
    expect(selectExams([one], 'Испитот е на 20.01.2027.')).toStrictEqual([
      math,
    ]);
    expect(selectExams([one], 'Испитот беше на 20.01.2026.')).toStrictEqual([]);
    expect(selectExams([all], 'На 20 јануари имате испит.')).toStrictEqual([]);
    expect(
      selectExams([all], 'На 20 јануари е.', 'кога е веб програмирање'),
    ).toStrictEqual([web]);

    const calculus = {
      ...web,
      courses: ['Калкулус', 'Математика 1'],
      title: 'Калкулус/ Математика 1',
    };

    expect(
      selectExams(
        [{ items: [calculus, web], type: 'exams' }],
        'Математика 1 е на 20.01.2027.',
      ),
    ).toStrictEqual([calculus]);

    const statistics = { ...web, title: 'Статистика' };
    const probability = { ...web, title: 'Веројатност и статистика' };

    expect(
      selectExams(
        [{ items: [statistics, probability], type: 'exams' }],
        'Веројатност и статистика е на 20.01.2027.',
      ),
    ).toStrictEqual([probability]);
    expect(
      selectExams([all, one], '20.01.: Математика 3 и Веб програмирање'),
    ).toStrictEqual([web, math]);
  });

  it('counts down and shows where the exam is', () => {
    render(
      <ChatWidgets
        answer="Испитот по Математика 3 е на 20.01.2027 во 12:00."
        widgets={[one]}
      />,
    );

    const card = within(screen.getByTestId('widget-exams'));

    expect(card.getByRole('listitem')).toHaveTextContent('за 2 дена');
    expect(card.getByRole('listitem')).toHaveTextContent('Сре, 20 јан');
    expect(card.getByRole('listitem')).toHaveTextContent('12:00–15:00');
    expect(card.getByText('315, лаб. 138, Б1')).toBeInTheDocument();
    expect(card.getByRole('link', { name: 'ТМФ' })).toHaveAttribute(
      'href',
      'https://maps.google.com/?cid=11203061637219731591',
    );
    expect(
      card.getByRole('button', { name: 'Додај во календар' }),
    ).toBeInTheDocument();
  });

  it('leaves out rooms the answer lists', () => {
    render(
      <ChatWidgets
        answer="На 20.01.2027 е, во 315, 138 и Б1."
        widgets={[one]}
      />,
    );

    expect(screen.queryByText('315, лаб. 138, Б1')).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Бараки' })).toBeInTheDocument();
  });

  it('gives an exam the same calendar ID in every file', () => {
    expect(EXAM_ID.exec(examsCalendar(translators.mk, [web, math]))?.[0]).toBe(
      EXAM_ID.exec(examsCalendar(translators.mk, [web]))?.[0],
    );
  });

  it('copes with a room list that has an empty entry', () => {
    render(
      <ChatWidgets
        answer="Испитот е на 20 јануари"
        widgets={[{ ...one, items: [{ ...math, rooms: '315,' }] }]}
      />,
    );

    expect(screen.getByText('315,')).toBeInTheDocument();
  });

  it('says a past exam passed, with nothing to add to a calendar', () => {
    vi.setSystemTime(at('2027-01-22T10:00:00Z'));
    render(
      <ChatWidgets
        answer="На 20.01.2027 е."
        widgets={[one]}
      />,
    );

    expect(screen.getByTestId('widget-exams')).toHaveTextContent('Помина');
    expect(
      screen.queryByRole('button', { name: 'Додај во календар' }),
    ).not.toBeInTheDocument();
  });

  it('writes the exams to a calendar with a reminder', () => {
    const file = examsCalendar(translators.mk, [math, web]).replaceAll(
      '\r\n ',
      '',
    );

    expect(file).toContain('DTSTART;TZID=Europe/Skopje:20270120T120000');
    expect(file).toContain('DTEND;TZID=Europe/Skopje:20270120T150000');
    expect(file).toContain('SUMMARY:Испит: Математика 3');
    expect(file).toContain(
      String.raw`LOCATION:315\, лаб. 138\, Б1 · ТМФ\, Бараки`,
    );
    expect(file).toContain('DTSTART;VALUE=DATE:20270120');
    expect(file).toContain('DTEND;VALUE=DATE:20270121');
    expect(file.match(/TRIGGER:-P1D/gu)).toHaveLength(2);
  });

  it('calls a midterm a midterm in the calendar', () => {
    expect(
      examsCalendar(translators.mk, [
        { ...math, session: '2026/2027 Зимски - Прв Колоквиум' },
      ]),
    ).toContain('SUMMARY:Колоквиум: Математика 3');
  });

  it('writes a session to a calendar from its first to its last day', () => {
    const file = examSessionsCalendar(translators.mk, [
      {
        ends: '2027-02-12',
        session: SESSION,
        starts: '2027-01-18',
      },
    ]).replaceAll('\r\n ', '');

    expect(file).toContain('DTSTART;VALUE=DATE:20270118');
    expect(file).toContain('DTEND;VALUE=DATE:20270213');
    expect(file).toContain('SUMMARY:Испити: 2026/2027 Јануари');
  });

  describe('a list for a program', () => {
    const program: ExamsWidget = {
      items: [
        programExam('Дигитизација', 19, false),
        programExam(MATH, 20, true),
        programExam('Роботика', 21, false),
        programExam('Алгоритми', 22, true),
        programExam('Економија', 23, false),
        programExam('Криптографија', 24, false),
      ],
      type: 'exams',
    };
    const answer = program.items
      .map(({ date, title }) => `${title}: ${date.slice(-2)}.01.2027`)
      .join('; ');

    const show = () => {
      render(
        <ChatWidgets
          answer={answer}
          widgets={[program]}
        />,
      );

      return within(screen.getByTestId('widget-exams'));
    };

    it('lists the mandatory exams first and folds the rest', () => {
      const card = show();

      expect(card.getByText('Задолжителни')).toBeInTheDocument();
      expect(card.getByText('Изборни')).toBeInTheDocument();
      expect(
        card.getAllByRole('listitem').map((item) => item.textContent),
      ).toStrictEqual([
        expect.stringContaining(MATH),
        expect.stringContaining('Алгоритми'),
        expect.stringContaining('Дигитизација'),
        expect.stringContaining('Роботика'),
      ]);
      expect(card.getAllByText(SESSION)).toHaveLength(1);

      fireEvent.click(
        card.getByRole('button', { name: 'Прикажи ги сите (6)' }),
      );
      expect(card.getAllByRole('listitem')).toHaveLength(6);
    });

    it('lets the student choose what goes in the calendar', () => {
      const download = vi
        .spyOn(calendar, 'downloadCalendar')
        .mockReturnValue(undefined);
      const card = show();

      fireEvent.click(card.getByRole('button', { name: 'Додај во календар' }));
      expect(download).not.toHaveBeenCalled();
      expect(
        card
          .getAllByRole('checkbox', { checked: true })
          .map((box) => box.closest('label')?.textContent),
      ).toStrictEqual([MATH, 'Алгоритми']);

      fireEvent.click(card.getByRole('checkbox', { name: 'Роботика' }));
      fireEvent.click(card.getByRole('checkbox', { name: 'Алгоритми' }));
      fireEvent.click(
        card.getByRole('button', { name: 'Додај во календар (2)' }),
      );

      const file = download.mock.calls[0]?.[0] ?? '';
      expect(file.match(/SUMMARY:.+/gu)).toStrictEqual([
        'SUMMARY:Испит: Математика 3',
        'SUMMARY:Испит: Роботика',
      ]);
      expect(card.queryByRole('checkbox')).not.toBeInTheDocument();
    });
  });
});
