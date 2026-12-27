import { render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { examsCalendar, examSessionsCalendar } from '@/lib/calendar';
import { translators } from '@/lib/i18n';
import { type ExamsWidget, parseWidget, selectExams } from '@/lib/widgets';

const math = {
  buildings: ['ТМФ', 'Бараки'],
  date: '2027-01-20',
  ends: '15:00',
  rooms: '315, лаб. 138, Б1',
  session: '2026/2027 Јануари',
  starts: '12:00',
  title: 'Математика 3',
};
const web = {
  date: '2027-01-20',
  session: '2026/2027 Јануари',
  title: 'Веб програмирање',
};
const one: ExamsWidget = {
  course: 'Математика 3',
  items: [math],
  type: 'exams',
};
const all: ExamsWidget = { items: [web, math], type: 'exams' };
const at = (instant: string): number =>
  Temporal.Instant.from(instant).epochMilliseconds;

const EXAM_ID = /UID:exam-.+/u;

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
        course: 'Математика 3',
        items: [
          math,
          { ...math, date: '20.01.2027' },
          { ...web, ends: '10:00', starts: '12:00' },
        ],
        type: 'exams',
      }),
    ).toStrictEqual({
      course: 'Математика 3',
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
        session: '2026/2027 Јануари',
        starts: '2027-01-18',
      },
    ]).replaceAll('\r\n ', '');

    expect(file).toContain('DTSTART;VALUE=DATE:20270118');
    expect(file).toContain('DTEND;VALUE=DATE:20270213');
    expect(file).toContain('SUMMARY:Испити: 2026/2027 Јануари');
  });
});
