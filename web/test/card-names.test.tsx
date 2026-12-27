import { render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import { examsCalendar, timetableCalendar } from '@/lib/calendar';
import { type Language, translators } from '@/lib/i18n';
import { LanguageContext } from '@/lib/use-language';
import { parseWidgets } from '@/lib/widgets';

const UID = /^UID:.+$/gmu;
const SEMESTER = /^Семестар/u;
const uids = (file: null | string) => file?.match(UID);
const DATABASES = 'Бази на податоци';

const WIDGETS = parseWidgets([
  {
    entries: [
      {
        course: DATABASES,
        courseEn: 'Databases',
        day: 'Понеделник',
        ends: '12:00',
        staff: [],
        starts: '10:00',
      },
    ],
    type: 'timetable',
  },
  {
    course: DATABASES,
    items: [
      {
        coursesEn: ['Databases'],
        date: '2027-01-20',
        session: 'Јануари',
        title: DATABASES,
      },
    ],
    type: 'exams',
  },
  {
    items: [
      {
        amount: 2_000,
        perItem: '200 ден. × Број на признаени испити',
        revenueCode: '723019',
        title: 'Промена на студиска програма',
        url: 'https://payments.finki-hub.com/program-change/',
        variants: [{ amount: 3_000, label: 'Од понова акредитација' }],
        when: 'секој семестар',
      },
    ],
    payee: 'Трезор',
    type: 'payments',
  },
  {
    items: [
      {
        creditPrices: [
          {
            label: 'Државна квота',
            price: 205,
            url: 'https://payments.finki-hub.com/participation/?choice=state',
          },
        ],
        revenueCode: '723012',
        title: 'Партиципација',
        url: 'https://payments.finki-hub.com/participation/',
      },
    ],
    payee: 'Трезор',
    type: 'payments',
  },
]);

const show = (language: Language, answer: string) => {
  render(
    <LanguageContext value={language}>
      <ChatWidgets
        answer={answer}
        widgets={WIDGETS}
      />
    </LanguageContext>,
  );
};

const card = (name: string) => within(screen.getByTestId(`widget-${name}`));

describe('names in the calendar files', () => {
  const exam = {
    coursesEn: ['Databases'],
    date: '2027-01-20',
    session: 'Јануари',
    title: DATABASES,
  };
  const timetable = {
    end: '2027-01-15',
    entries: [
      {
        course: DATABASES,
        courseEn: 'Databases',
        day: 'Понеделник' as const,
        ends: '12:00',
        staff: [],
        starts: '10:00',
      },
    ],
    start: '2026-10-05',
    type: 'timetable' as const,
  };

  it('are translated, while the events stay the same ones', () => {
    const { en, mk } = translators;

    expect(examsCalendar(en, [exam])).toContain('Databases');
    expect(uids(examsCalendar(en, [exam]))).toStrictEqual(
      uids(examsCalendar(mk, [exam])),
    );
    expect(timetableCalendar(en, timetable)).toContain('SUMMARY:Databases');
    expect(uids(timetableCalendar(en, timetable))).toStrictEqual(
      uids(timetableCalendar(mk, timetable)),
    );
  });
});

describe('names on the cards', () => {
  beforeEach(() => {
    vi.useFakeTimers({
      now: Temporal.Instant.from('2027-01-18T10:00:00Z').epochMilliseconds,
      shouldAdvanceTime: true,
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('shows English course names outside Macedonian', () => {
    show('sq', 'Provimi është më 20 janar 2027.');

    expect(card('timetable').getByText('Databases')).toBeVisible();

    const exams = card('exams');

    expect(exams.getByText('Databases')).toBeVisible();
    // The schedule lists the exam under this name.
    expect(exams.getByText(DATABASES)).toHaveAttribute('lang', 'mk');
  });

  it('keeps the Macedonian names in Macedonian', () => {
    show('mk', 'Испитот е на 20 јануари 2027.');

    expect(card('timetable').getByText(DATABASES)).toBeVisible();
    expect(card('exams').getByText(DATABASES)).toBeVisible();
    expect(screen.queryByText('Databases')).not.toBeInTheDocument();
  });

  it('translates the fees', () => {
    show('tr', 'Program değişikliği 3.000 denar tutar.');

    const payments = card('payments');

    expect(payments.getByText('Program değişikliği')).toBeVisible();
    expect(payments.getByText('Daha yeni akreditasyona')).toBeVisible();
    expect(payments.getByText('her yarıyıl')).toBeVisible();
    expect(
      payments.getByText('+ 200 den. × tanınan sınav sayısı'),
    ).toBeVisible();
  });

  it.each([
    [
      'mk' as const,
      'Партиципацијата во државна квота за 30 кредити е 6.150 денари.',
      'Државна квота, 30 кредити',
    ],
    [
      'en' as const,
      'Participation in the state quota is 6,150 denars for 30 credits.',
      'State quota, 30 credits',
    ],
  ])('names the credits in %s', (language, answer, label) => {
    show(language, answer);

    expect(card('payments').getByText(label)).toBeVisible();
  });
});

describe('the semester on a course card', () => {
  it.each([
    ['It is a 4th semester course.', true],
    ['Lënda është në semestër 4.', true],
    ['Ders 4. yarıyılda.', true],
    ['The programme lasts 4 semesters.', false],
    ['Programı 4 yarıyıl sürer.', false],
  ])('after "%s"', (answer, stated) => {
    render(
      <ChatWidgets
        answer={`ОС. ${answer}`}
        widgets={[
          {
            abbreviation: 'ОС',
            code: 'F23L2S017',
            name: 'Оперативни системи',
            semester: 4,
            type: 'course',
          },
        ]}
      />,
    );

    const course = card('course');

    expect(course.getByText('F23L2S017')).toBeVisible();
    expect(course.queryAllByText(SEMESTER)).toHaveLength(stated ? 0 : 1);
  });
});
