import { render, screen, within } from '@testing-library/react';
import { renderToString } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ChatWidgets } from '@/components/chat/chat-widgets';
import {
  consultationsCalendar,
  semesterCalendar,
  semesterProgress,
} from '@/lib/calendar';
import { translators } from '@/lib/i18n';
import {
  type ChatWidget,
  type ConsultationsWidget,
  parseWidget,
  selectPeople,
  selectRooms,
  selectSemesters,
  type Semester,
  type StaffWidget,
} from '@/lib/widgets';

const TODAY = '2026-12-01';
const TITLE_THEN_OPEN = /ПРАКСАОтвори$/u;
const BOBAN = 'Бобан Јоксимоски';

const staff: StaffWidget = {
  consultations: 'https://consultations.finki.ukim.mk/display/boban.joksimoski',
  email: 'boban.joksimoski@finki.ukim.mk',
  institute: 'Институт за софтверско инженерство',
  name: BOBAN,
  office: 'Ф14',
  photo: 'https://finki.ukim.mk/wp-content/uploads/boban.jpg',
  position: 'Вонреден професор',
  profile: 'https://finki.ukim.mk/kadar/d-r-boban-joksimoski/',
  timetable:
    'https://timetables.finki-hub.com/?view=teacher&entity=%D0%91%D0%BE%D0%B1%D0%B0%D0%BD',
  title: 'д-р',
  type: 'staff',
};

const consultations: ConsultationsWidget = {
  name: BOBAN,
  slots: [
    {
      date: '2026-11-30',
      day: 'Понеделник',
      ends: '14:00',
      place: 'Ф14',
      starts: '12:00',
    },
    {
      date: TODAY,
      day: 'Вторник',
      ends: '16:00',
      place: 'Ф14, Online',
      starts: '14:00',
    },
    {
      date: '2026-12-03',
      day: 'Четврток',
      ends: '16:00',
      starts: '14:00',
    },
  ],
  type: 'consultations',
};

const winter: Semester = {
  end: '2027-01-15',
  enrollmentEnd: '2026-09-23',
  enrollmentStart: '2026-09-15',
  kind: 'WINTER',
  start: '2026-10-01',
  year: '2026-27',
};

const rooms: ChatWidget = {
  rooms: [
    {
      booking: 'https://mrbs.finki.ukim.mk/index.php?room=13',
      building: 'ТМФ',
      capacity: 60,
      directions: 'Нагоре по скалите, па десно',
      floor: '1',
      kind: 'Предавална',
      name: '203',
      timetable: 'https://timetables.finki-hub.com/?view=classroom&entity=203',
    },
    { name: 'Б2.1' },
  ],
  type: 'rooms',
};

describe('parseWidget for people, rooms and semesters', () => {
  it('drops foreign links and addresses outside FINKI', () => {
    expect(
      parseWidget({
        ...staff,
        email: 'someone@gmail.com',
        photo: 'https://evil.example/x.jpg',
        timetable: 'https://evil.example/?view=teacher&entity=x',
      }),
    ).toStrictEqual({
      consultations: staff.consultations,
      institute: staff.institute,
      name: staff.name,
      office: staff.office,
      position: staff.position,
      profile: staff.profile,
      title: staff.title,
      type: 'staff',
    });
  });

  it('keeps photos only from the uploads folder the optimizer allows', () => {
    expect(
      parseWidget({ ...staff, photo: 'https://finki.ukim.mk/kadar/boban.jpg' }),
    ).not.toHaveProperty('photo');
    expect(parseWidget(staff)).toHaveProperty('photo', staff.photo);
  });

  it('keeps only well-formed consultation slots', () => {
    expect(
      parseWidget({
        ...consultations,
        slots: [
          ...consultations.slots,
          { date: 'утре', day: 'Вторник', ends: '16:00', starts: '14:00' },
          { date: TODAY, day: 'Funday', ends: '16:00', starts: '14:00' },
        ],
      }),
    ).toStrictEqual(consultations);
  });

  it('keeps meeting links only on known services and a valid read time', () => {
    const parsed = parseWidget({
      ...consultations,
      slots: [
        { ...consultations.slots[1], link: 'https://teams.microsoft.com/l/a' },
        { ...consultations.slots[2], link: 'https://evil.example/a' },
      ],
      updatedAt: '2026-11-30T21:40+01:00',
    });
    const badTime = parseWidget({ ...consultations, updatedAt: 'јуче' });

    expect(parsed).toMatchObject({
      slots: [{ link: 'https://teams.microsoft.com/l/a' }, {}],
      updatedAt: '2026-11-30T21:40+01:00',
    });
    expect((parsed as ConsultationsWidget).slots[1]?.link).toBeUndefined();
    expect(badTime).not.toHaveProperty('updatedAt');
  });

  it('rejects dates that do not exist', () => {
    expect(
      parseWidget({
        semesters: [{ ...winter, end: '2026-13-45' }],
        type: 'semester',
      }),
    ).toBeNull();
  });

  it('rejects semesters with unknown kinds or reversed dates', () => {
    expect(
      parseWidget({
        semesters: [
          { ...winter, kind: 'AUTUMN' },
          { ...winter, end: '2026-01-01' },
        ],
        type: 'semester',
      }),
    ).toBeNull();
    expect(
      parseWidget({ rooms: [{ capacity: -1, name: '203' }], type: 'rooms' }),
    ).toStrictEqual({ rooms: [{ name: '203' }], type: 'rooms' });
  });
});

describe('selection', () => {
  it('joins a person’s card and consultations and keeps those the answer names', () => {
    const other: StaffWidget = { name: 'Весна Димитрова', type: 'staff' };

    expect(
      selectPeople([consultations, staff, other], {
        answer: 'Проф. Јоксимоски има консултации во вторник.',
        today: TODAY,
      }),
    ).toStrictEqual([
      {
        consultations: {
          ...consultations,
          slots: consultations.slots.slice(1),
        },
        name: staff.name,
        staff,
      },
    ]);
  });

  it('needs the full name when two people share a surname', () => {
    const namesake: StaffWidget = { name: 'Марија Јоксимоска', type: 'staff' };
    const brother: StaffWidget = { name: 'Петар Јоксимоски', type: 'staff' };

    expect(
      selectPeople([staff, brother, namesake], {
        answer: 'Јоксимоски е на одмор.',
        today: TODAY,
      }),
    ).toStrictEqual([]);
    expect(
      selectPeople([staff, brother], {
        answer: 'Бобан Јоксимоски е на одмор.',
        today: TODAY,
      }).map((person) => person.name),
    ).toStrictEqual([BOBAN]);
  });

  it('finds a double surname by either part', () => {
    const ana: StaffWidget = {
      name: 'Ана Мадевска Богданова',
      type: 'staff',
    };
    const names = (answer: string, people: StaffWidget[] = [ana]) =>
      selectPeople(people, { answer, today: TODAY }).map(
        (person) => person.name,
      );

    expect(names('Консултации има Ана Мадевска Богдановска.')).toStrictEqual([
      ana.name,
    ]);
    expect(names('Professor Madevska is away.')).toStrictEqual([ana.name]);
    expect(
      names('Мадевска е на одмор.', [
        ana,
        { name: 'Ива Мадевска', type: 'staff' },
      ]),
    ).toStrictEqual([]);
  });

  it('leaves out a slot that already ended today', () => {
    const dates = (now: string) =>
      selectPeople([consultations], {
        answer: BOBAN,
        now,
        today: TODAY,
      })[0]?.consultations?.slots.map((slot) => `${slot.date} ${slot.starts}`);

    expect(dates(`${TODAY}T15:59`)?.[0]).toBe(`${TODAY} 14:00`);
    expect(dates(`${TODAY}T16:00`)?.[0]).not.toContain(TODAY);
  });

  it('merges consultation times found twice', () => {
    const [, tuesday, thursday] = consultations.slots;

    if (tuesday === undefined || thursday === undefined) {
      throw new Error('the fixture has three slots');
    }

    const first: ConsultationsWidget = { ...consultations, slots: [thursday] };
    const second: ConsultationsWidget = {
      ...consultations,
      slots: [tuesday, thursday],
    };

    expect(
      selectPeople([first, second], { answer: 'Јоксимоски', today: TODAY })[0]
        ?.consultations?.slots,
    ).toStrictEqual([tuesday, thursday]);
  });

  it('falls back to the person the question names', () => {
    const question = 'Кога има консултации Бобан Јоксимоски?';

    expect(
      selectPeople([consultations], {
        answer: 'Консултациите се во вторник.',
        question,
        today: TODAY,
      }).map((person) => person.name),
    ).toStrictEqual([BOBAN]);
    expect(
      selectPeople([consultations], {
        answer: 'Не најдов професор Јоксимовски.',
        question: 'Кога има консултации Јоксимовски?',
        today: TODAY,
      }),
    ).toStrictEqual([]);
  });

  it('finds a name written in Latin letters', () => {
    expect(
      selectPeople([consultations], {
        answer: 'Professor Boban Joksimoski’s office hours are on Tuesday.',
        today: TODAY,
      }).map((person) => person.name),
    ).toStrictEqual([BOBAN]);
    expect(
      selectPeople([{ name: 'Ана Мадевска Богданова', type: 'staff' }], {
        answer: 'Pišete ѝ на e-mail, prof. Madevska Bogdanova odgovara brzo.',
        today: TODAY,
      }),
    ).toHaveLength(1);
  });

  it('drops a person known only from consultations that are over', () => {
    expect(
      selectPeople([consultations], {
        answer: 'Јоксимоски нема термини.',
        today: '2026-12-10',
      }),
    ).toStrictEqual([]);
  });

  it('matches rooms only as whole words', () => {
    expect(
      selectRooms([rooms], 'Предавањето е во б2.1, не во 1203.').map(
        (room) => room.name,
      ),
    ).toStrictEqual(['Б2.1']);
  });

  it('shows a semester only when the answer gives one of its dates', () => {
    const widget: ChatWidget = { semesters: [winter], type: 'semester' };

    expect(
      selectSemesters([widget], 'Семестарот трае до 15 јануари.'),
    ).toHaveLength(1);
    expect(selectSemesters([widget], 'Настава до 15.01.2027.')).toHaveLength(1);
    expect(
      selectSemesters([widget], 'Запишувањето беше до 23.9.'),
    ).toHaveLength(1);
    expect(selectSemesters([widget], 'Испитот е на 15 февруари.')).toHaveLength(
      0,
    );
    expect(selectSemesters([widget], 'Денес е 1 декември.')).toHaveLength(0);
  });

  it('shows the semester a question asks about by name', () => {
    const summer: Semester = {
      end: '2027-06-04',
      kind: 'SUMMER',
      start: '2027-02-15',
      year: '2026-2027',
    };
    const widget: ChatWidget = {
      semesters: [winter, summer],
      type: 'semester',
    };
    const answer = 'Наставата завршува на 12 јануари.';
    const kinds = (question: string) =>
      selectSemesters([widget], answer, question).map(({ kind }) => kind);

    expect(kinds('Кога завршува зимскиот семестар?')).toStrictEqual(['WINTER']);
    expect(kinds('Koga pocnuva letniot semestar?')).toStrictEqual(['SUMMER']);
    expect(kinds('Колку трае семестарот?')).toStrictEqual(['WINTER', 'SUMMER']);
    expect(kinds('Кога е испитот по зимски предмети?')).toStrictEqual([]);
  });
});

describe('calendar files', () => {
  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  const NOW = new Date('2026-12-01T10:00:00Z');

  it('adds each consultation as a one-off event in Skopje time', () => {
    const calendar = consultationsCalendar(translators.mk, consultations, NOW);

    expect(calendar).toContain('DTSTART;TZID=Europe/Skopje:20261201T140000');
    expect(calendar).toContain('SUMMARY:Консултации: Бобан Јоксимоски');
    expect(calendar).toContain(String.raw`LOCATION:Ф14\, Online`);
    expect(calendar).not.toContain('RRULE:FREQ=WEEKLY');
  });

  it('adds the semester dates as all-day events', () => {
    const calendar = semesterCalendar(translators.mk, winter, NOW);

    expect(calendar).toContain('DTSTART;VALUE=DATE:20260915');
    expect(calendar).toContain('DTEND;VALUE=DATE:20260924');
    expect(calendar).toContain('SUMMARY:Почеток: Зимски семестар 2026/27');
    expect(calendar).toContain('DTEND;VALUE=DATE:20270116');
  });

  it('measures the semester in weeks', () => {
    expect(semesterProgress(winter, TODAY)).toStrictEqual({
      daysLeft: 45,
      kind: 'running',
      percent: 58,
      week: 9,
      weeks: 16,
    });
    expect(semesterProgress(winter, '2026-09-29')).toStrictEqual({
      days: 2,
      kind: 'upcoming',
    });
    expect(semesterProgress(winter, '2027-02-01').kind).toBe('finished');
  });
});

describe('ChatWidgets people, rooms and semester cards', () => {
  beforeEach(() => {
    vi.useFakeTimers({
      // eslint-disable-next-line unicorn/prefer-temporal -- the app reads the time through Date.
      now: new Date(2_026, 11, 1, 9),
      toFake: ['Date'],
    });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('leaves out consultations with no times and a page the answer links', () => {
    const { rerender } = render(
      <ChatWidgets
        answer="Јоксимоски е на одмор."
        widgets={[staff]}
      />,
    );

    expect(
      screen.getByRole('heading', { name: 'Консултации' }),
    ).toBeInTheDocument();

    rerender(
      <ChatWidgets
        answer={`Јоксимоски ги објавува [термините](${staff.consultations ?? ''}).`}
        widgets={[staff]}
      />,
    );

    expect(screen.getByRole('region', { name: BOBAN })).toBeInTheDocument();
    expect(
      screen.queryByRole('heading', { name: 'Консултации' }),
    ).not.toBeInTheDocument();
  });

  it('shows contact details and only upcoming consultations', () => {
    render(
      <ChatWidgets
        answer="Јоксимоски има консултации во вторник."
        widgets={[staff, consultations]}
      />,
    );

    const card = screen.getByRole('region', { name: BOBAN });

    expect(card).toHaveTextContent('д-р, Вонреден професор');
    expect(
      within(card).getByRole('link', {
        name: 'boban.joksimoski@finki.ukim.mk',
      }),
    ).toHaveAttribute('href', 'mailto:boban.joksimoski@finki.ukim.mk');
    expect(card).toHaveTextContent('Кабинет: Ф14');
    expect(card).toHaveTextContent('Денес');
    expect(card).toHaveTextContent('Вто, 1 дек');
    expect(card).toHaveTextContent('Чет, 3 дек');
    expect(card).not.toHaveTextContent('12:00–14:00');
    expect(
      within(card).getByRole('link', { name: 'Сите термини' }),
    ).toHaveAttribute('href', staff.consultations);
    expect(
      within(card).getByRole('button', { name: 'Додај во календар' }),
    ).toBeInTheDocument();
    expect(
      within(card).getByRole('link', { name: 'Распоред на часови' }),
    ).toHaveAttribute('href', staff.timetable);
  });

  it('leaves out the card links the answer already gives', () => {
    render(
      <ChatWidgets
        answer={`Јоксимоски има консултации во вторник ([термини](${staff.consultations ?? ''})).`}
        widgets={[staff, consultations]}
      />,
    );

    const card = screen.getByRole('region', { name: BOBAN });

    expect(
      within(card).queryByRole('link', { name: 'Сите термини' }),
    ).not.toBeInTheDocument();
    expect(
      within(card).getByRole('link', { name: 'Профил на ФИНКИ' }),
    ).toBeInTheDocument();
  });

  it('links an online consultation and says when stale slots were read', () => {
    render(
      <ChatWidgets
        answer="Јоксимоски има консултации во вторник."
        widgets={[
          staff,
          {
            ...consultations,
            slots: [
              {
                date: TODAY,
                day: 'Вторник',
                ends: '16:00',
                link: 'https://teams.microsoft.com/l/a',
                starts: '14:00',
              },
            ],
            updatedAt: '2026-11-30T21:40+01:00',
          },
        ]}
      />,
    );

    const card = screen.getByRole('region', { name: BOBAN });

    expect(
      within(card).getByRole('link', { name: 'Онлајн линк' }),
    ).toHaveAttribute('href', 'https://teams.microsoft.com/l/a');
    expect(card).toHaveTextContent('моментално не е достапна');
    expect(card).toHaveTextContent('21:40');
  });

  it('shows room facts, directions and the booking link', () => {
    render(
      <ChatWidgets
        answer="Часот е во 203 во ТМФ."
        widgets={[rooms]}
      />,
    );

    const section = screen.getByRole('region', { name: 'Простории' });

    // The room and the map of its building share one card.
    expect(within(section).getAllByRole('listitem')).toHaveLength(2);
    expect(
      within(section).getByTitle('Мапа: Технолошко-металуршки факултет (ТМФ)'),
    ).toBeInTheDocument();
    expect(screen.queryByTestId('widget-buildings')).toBeNull();
    expect(section).toHaveTextContent('Места60');
    expect(section).toHaveTextContent('Нагоре по скалите, па десно');
    expect(
      within(section).getByRole('link', { name: 'Резервации на просторијата' }),
    ).toHaveAttribute('href', 'https://mrbs.finki.ukim.mk/index.php?room=13');
    expect(
      within(section).getByRole('link', { name: 'Часови во просторијата' }),
    ).toHaveAttribute(
      'href',
      'https://timetables.finki-hub.com/?view=classroom&entity=203',
    );
  });

  it('calls floor 0 the ground floor', () => {
    render(
      <ChatWidgets
        answer="Б2.2 е во Бараките."
        widgets={[{ rooms: [{ floor: '0', name: 'Б2.2' }], type: 'rooms' }]}
      />,
    );

    expect(screen.getByRole('region', { name: 'Простории' })).toHaveTextContent(
      'КатПриземје',
    );
  });

  it('skips an excerpt that only repeats the title', () => {
    render(
      <ChatWidgets
        answer="Види https://finki.ukim.mk/?p=7 и https://finki.ukim.mk/?p=8."
        widgets={[
          {
            board: 'огласи',
            items: [
              {
                excerpt: 'ОГЛАС ЗА  СТУДЕНТСКА ПРАКСА',
                id: 7,
                title: 'ОГЛАС ЗА СТУДЕНТСКА ПРАКСА',
                url: 'https://finki.ukim.mk/?p=7',
              },
              {
                excerpt: 'Пракса во Скопје: Агенцијата бара студенти.',
                id: 8,
                title: 'Пракса во Скопје',
                url: 'https://finki.ukim.mk/?p=8',
              },
            ],
            type: 'announcements',
          },
        ]}
      />,
    );

    const [first, second] = screen.getAllByRole('link');

    expect(first).toHaveTextContent(TITLE_THEN_OPEN);
    expect(second).toHaveTextContent(
      'Пракса во СкопјеАгенцијата бара студенти.',
    );
  });

  it('shows where the semester is', () => {
    render(
      <ChatWidgets
        answer="Зимскиот семестар завршува на 15.1.2027."
        widgets={[{ semesters: [winter], type: 'semester' }]}
      />,
    );

    const card = screen.getByRole('region', {
      name: 'Зимски семестар 2026/27',
    });

    expect(card).toHaveTextContent('01.10.2026 – 15.01.2027');
    expect(card).toHaveTextContent('Недела 9 од 16 · уште 45 дена');
    expect(within(card).getByRole('progressbar')).toHaveAttribute(
      'value',
      '58',
    );
    expect(card).toHaveTextContent('Запишување: 15.09.2026 – 23.09.2026');
  });

  it('leaves date-dependent cards to the browser when rendered on the server', () => {
    const html = renderToString(
      <ChatWidgets
        answer="Јоксимоски е во 203 до 15 јануари."
        widgets={[
          staff,
          consultations,
          rooms,
          { semesters: [winter], type: 'semester' },
        ]}
      />,
    );

    expect(html).toContain('widget-rooms');
    expect(html).not.toContain('widget-person');
    expect(html).not.toContain('widget-semester');
  });

  it('shows nobody the answer does not name', () => {
    const { container } = render(
      <ChatWidgets
        answer="Не најдов таков професор."
        widgets={[staff, consultations, rooms]}
      />,
    );

    expect(container).toBeEmptyDOMElement();
  });
});
