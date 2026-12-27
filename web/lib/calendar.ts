import {
  fill,
  listItem,
  type TKey,
  type Translate,
  translators,
} from '@/lib/i18n';
import {
  type ConsultationsWidget,
  courseTitle,
  type Exam,
  type ExamSession,
  examTitle,
  type Semester,
  type TimetableEntry,
  type TimetableWidget,
  type Weekday,
} from '@/lib/widgets';

// JavaScript's getUTCDay numbering: Sunday is 0.
const DAY_NUMBERS: Record<Weekday, number> = {
  Вторник: 2,
  Недела: 0,
  Петок: 5,
  Понеделник: 1,
  Сабота: 6,
  Среда: 3,
  Четврток: 4,
};

const KIND_LABELS: Record<string, TKey> = {
  ав: 'widgets.kind.av',
  лв: 'widgets.kind.lv',
  п: 'widgets.kind.p',
};

// Times in the timetable are local Skopje time, so the file names the zone and
// carries its rules for calendars that do not know it.
const SKOPJE_ZONE = [
  'BEGIN:VTIMEZONE',
  'TZID:Europe/Skopje',
  'BEGIN:STANDARD',
  'DTSTART:19701025T030000',
  'RRULE:FREQ=YEARLY;BYMONTH=10;BYDAY=-1SU',
  'TZOFFSETFROM:+0200',
  'TZOFFSETTO:+0100',
  'TZNAME:CET',
  'END:STANDARD',
  'BEGIN:DAYLIGHT',
  'DTSTART:19700329T020000',
  'RRULE:FREQ=YEARLY;BYMONTH=3;BYDAY=-1SU',
  'TZOFFSETFROM:+0100',
  'TZOFFSETTO:+0200',
  'TZNAME:CEST',
  'END:DAYLIGHT',
  'END:VTIMEZONE',
];

export const kindLabel = (
  t: Translate,
  kind: string | undefined,
): string | undefined => {
  const key = kind === undefined ? undefined : KIND_LABELS[kind];

  return key === undefined ? kind : t(key);
};

const escapeText = (value: string): string =>
  value
    .replaceAll('\\', '\\\\')
    .replaceAll(';', String.raw`\;`)
    .replaceAll(',', String.raw`\,`)
    .replaceAll(/\r?\n/gu, String.raw`\n`);

// Lines longer than 75 octets continue on the next line after a space; Cyrillic
// takes two octets per letter, so this counts bytes, not characters.
const fold = (line: string): string => {
  const encoder = new TextEncoder();
  const pieces: string[] = [];
  let current = '';
  let size = 0;

  for (const char of line) {
    const bytes = encoder.encode(char).length;
    const limit = pieces.length === 0 ? 75 : 74;

    if (size + bytes > limit) {
      pieces.push(current);
      current = '';
      size = 0;
    }

    current += char;
    size += bytes;
  }

  pieces.push(current);
  return pieces.join('\r\n ');
};

const compactDate = (isoDate: string): string => isoDate.replaceAll('-', '');

const compactTime = (time: string): string => `${time.replace(':', '')}00`;

/* eslint-disable unicorn/prefer-temporal -- browser support is required here. */
// The first date on or after the semester start that falls on the entry's day.
const firstDate = (start: string, day: Weekday): string => {
  const date = new Date(`${start}T00:00:00Z`);
  const offset = (DAY_NUMBERS[day] - date.getUTCDay() + 7) % 7;

  date.setUTCDate(date.getUTCDate() + offset);
  return date.toISOString().slice(0, 10);
};

const stamp = (now: Date): string =>
  `${now.toISOString().replaceAll(/[-:]/gu, '').slice(0, 15)}Z`;

const keyHash = (key: string): string => {
  let hash = 0;

  for (const char of key) {
    hash = (hash * 31 + (char.codePointAt(0) ?? 0)) % 2_147_483_647;
  }

  return hash.toString(36);
};

const uid = (key: string, index: number): string =>
  `${index}-${keyHash(key)}@finki-hub.com`;

// The same exam or session keeps its UID in every file, so adding it again
// updates the event instead of repeating it.
const examUid = (parts: readonly string[]): string =>
  `exam-${keyHash(parts.join('|'))}@finki-hub.com`;

const EVENT_START = 'BEGIN:VEVENT';
const EVENT_END = 'END:VEVENT';

type EventInput = {
  daysOff: readonly string[];
  entry: TimetableEntry;
  index: number;
  now: Date;
  period: { end: string; start: string };
  t: Translate;
};

const eventLines = ({
  daysOff,
  entry,
  index,
  now,
  period,
  t,
}: EventInput): string[] => {
  const day = compactDate(firstDate(period.start, entry.day));
  const kind = kindLabel(t, entry.kind);
  const course = courseTitle(t, entry);
  const summary = kind === undefined ? course : `${course} (${kind})`;
  const description = [
    entry.staff.length > 0 ? entry.staff.join(', ') : undefined,
    entry.groups === undefined
      ? undefined
      : fill(t('calendar.groups'), { name: entry.groups }),
  ].filter((line) => line !== undefined);

  return [
    EVENT_START,
    `UID:${uid([entry.course, entry.day, entry.starts, entry.room ?? ''].join('|'), index)}`,
    `DTSTAMP:${stamp(now)}`,
    `DTSTART;TZID=Europe/Skopje:${day}T${compactTime(entry.starts)}`,
    `DTEND;TZID=Europe/Skopje:${day}T${compactTime(entry.ends)}`,
    // UNTIL must be in UTC; 22:59:59Z is the last second of the day in winter time.
    `RRULE:FREQ=WEEKLY;UNTIL=${compactDate(period.end)}T225959Z`,
    ...daysOff
      .filter((date) => firstDate(date, entry.day) === date)
      .map(
        (date) =>
          `EXDATE;TZID=Europe/Skopje:${compactDate(date)}T${compactTime(entry.starts)}`,
      ),
    `SUMMARY:${escapeText(summary)}`,
    ...(entry.room === undefined ? [] : [`LOCATION:${escapeText(entry.room)}`]),
    ...(description.length === 0
      ? []
      : [`DESCRIPTION:${escapeText(description.join('\n'))}`]),
    EVENT_END,
  ];
};

const calendarFile = (events: readonly string[]): string => {
  const lines = [
    'BEGIN:VCALENDAR',
    'VERSION:2.0',
    'PRODID:-//ФИНКИ Хаб//Распоред//MK',
    'CALSCALE:GREGORIAN',
    'METHOD:PUBLISH',
    ...SKOPJE_ZONE,
    ...events,
    'END:VCALENDAR',
  ];

  return `${lines.map(fold).join('\r\n')}\r\n`;
};

// An iCalendar file with each class as a weekly event for the semester, or null
// when the timetable has no semester dates to repeat within.
export const timetableCalendar = (
  t: Translate,
  widget: TimetableWidget,
  now: Date = new Date(),
): null | string => {
  const { daysOff = [], end, start } = widget;

  return start === undefined || end === undefined
    ? null
    : calendarFile(
        widget.entries.flatMap((entry, index) =>
          eventLines({ daysOff, entry, index, now, period: { end, start }, t }),
        ),
      );
};

// Each listed consultation as a one-off event; the list covers about two weeks.
export const consultationsCalendar = (
  t: Translate,
  widget: ConsultationsWidget,
  now: Date = new Date(),
): string => {
  const summary = escapeText(
    fill(t('calendar.consultations'), { name: widget.name }),
  );

  return calendarFile(
    widget.slots.flatMap((slot, index) => [
      EVENT_START,
      `UID:${uid([widget.name, slot.date, slot.starts].join('|'), index)}`,
      `DTSTAMP:${stamp(now)}`,
      `DTSTART;TZID=Europe/Skopje:${compactDate(slot.date)}T${compactTime(slot.starts)}`,
      `DTEND;TZID=Europe/Skopje:${compactDate(slot.date)}T${compactTime(slot.ends)}`,
      `SUMMARY:${summary}`,
      ...(slot.place === undefined
        ? []
        : [`LOCATION:${escapeText(slot.place)}`]),
      EVENT_END,
    ]),
  );
};

const nextDay = (isoDate: string): string => {
  const date = new Date(`${isoDate}T00:00:00Z`);

  date.setUTCDate(date.getUTCDate() + 1);
  return date.toISOString().slice(0, 10);
};

const MIDTERM_RE = /колоквиум/iu;

// A reminder the day before, for the calendars that keep it.
const dayBeforeAlarm = (summary: string): string[] => [
  'BEGIN:VALARM',
  'ACTION:DISPLAY',
  `DESCRIPTION:${escapeText(summary)}`,
  'TRIGGER:-P1D',
  'END:VALARM',
];

// An exam's hours, or its whole day when the schedule gives none.
const examTimes = ({ date, ends, starts }: Exam): string[] =>
  starts === undefined
    ? [
        `DTSTART;VALUE=DATE:${compactDate(date)}`,
        `DTEND;VALUE=DATE:${compactDate(nextDay(date))}`,
      ]
    : [
        `DTSTART;TZID=Europe/Skopje:${compactDate(date)}T${compactTime(starts)}`,
        ...(ends === undefined
          ? []
          : [
              `DTEND;TZID=Europe/Skopje:${compactDate(date)}T${compactTime(ends)}`,
            ]),
      ];

export const examsCalendar = (
  t: Translate,
  exams: readonly Exam[],
  now: Date = new Date(),
): string =>
  calendarFile(
    exams.flatMap((exam) => {
      const kind = MIDTERM_RE.test(exam.session)
        ? 'calendar.midterm'
        : 'calendar.exam';
      const summary = fill(t(kind), { name: examTitle(t, exam) });
      const place = [exam.rooms, exam.buildings?.join(', ')]
        .filter((part) => part !== undefined)
        .join(' · ');

      return [
        EVENT_START,
        `UID:${examUid([exam.title, exam.date, exam.starts ?? ''])}`,
        `DTSTAMP:${stamp(now)}`,
        ...examTimes(exam),
        `SUMMARY:${escapeText(summary)}`,
        ...(place === '' ? [] : [`LOCATION:${escapeText(place)}`]),
        `DESCRIPTION:${escapeText(exam.session)}`,
        ...dayBeforeAlarm(summary),
        EVENT_END,
      ];
    }),
  );

// Each session as one all-day event from its first to its last day.
export const examSessionsCalendar = (
  t: Translate,
  sessions: readonly ExamSession[],
  now: Date = new Date(),
): string =>
  calendarFile(
    sessions.flatMap(({ ends, session, starts }) => [
      EVENT_START,
      `UID:${examUid([session, starts])}`,
      `DTSTAMP:${stamp(now)}`,
      `DTSTART;VALUE=DATE:${compactDate(starts)}`,
      `DTEND;VALUE=DATE:${compactDate(nextDay(ends))}`,
      `SUMMARY:${escapeText(fill(t(MIDTERM_RE.test(session) ? 'calendar.midterms' : 'calendar.exams'), { name: session }))}`,
      EVENT_END,
    ]),
  );

export const semesterLabel = (t: Translate, semester: Semester): string => {
  const kind = t(
    semester.kind === 'WINTER' ? 'semester.winter' : 'semester.summer',
  );

  return `${kind} ${semester.year.replace('-', '/')}`;
};

// All-day events for the semester's start, end and enrollment window.
export const semesterCalendar = (
  t: Translate,
  semester: Semester,
  now: Date = new Date(),
): string => {
  type DayEvent = { first: string; key: TKey; last: string };

  // Macedonian in every language, so the same event keeps its UID.
  const summaryIn = (language: Translate, key: TKey): string =>
    fill(language(key), { name: semesterLabel(language, semester) });
  const events: DayEvent[] = [
    ...(semester.enrollmentStart === undefined ||
    semester.enrollmentEnd === undefined
      ? []
      : [
          {
            first: semester.enrollmentStart,
            key: 'calendar.enrollment' as const,
            last: semester.enrollmentEnd,
          },
        ]),
    {
      first: semester.start,
      key: 'calendar.start',
      last: semester.start,
    },
    { first: semester.end, key: 'calendar.end', last: semester.end },
  ];

  return calendarFile(
    events.flatMap((event, index) => [
      EVENT_START,
      `UID:${uid([summaryIn(translators.mk, event.key), event.first].join('|'), index)}`,
      `DTSTAMP:${stamp(now)}`,
      `DTSTART;VALUE=DATE:${compactDate(event.first)}`,
      // An all-day event ends on the day after its last day.
      `DTEND;VALUE=DATE:${compactDate(nextDay(event.last))}`,
      `SUMMARY:${escapeText(summaryIn(t, event.key))}`,
      EVENT_END,
    ]),
  );
};
const DAY_MS = 86_400_000;

// Swedish dates are written as ISO ones.
const SKOPJE_NOW = new Intl.DateTimeFormat('sv-SE', {
  day: '2-digit',
  hour: '2-digit',
  hourCycle: 'h23',
  minute: '2-digit',
  month: '2-digit',
  timeZone: 'Europe/Skopje',
  year: 'numeric',
});

// The date and minute at the faculty, wherever the student is, as
// YYYY-MM-DDTHH:MM.
export const localNow = (now: Date = new Date()): string =>
  SKOPJE_NOW.format(now).replace(' ', 'T');

// Today's date at the faculty, as YYYY-MM-DD.
export const localToday = (now: Date = new Date()): string =>
  localNow(now).slice(0, 10);

export const dayNumber = (isoDate: string): number =>
  Math.round(Date.parse(`${isoDate}T00:00:00Z`) / DAY_MS);

// "Вто, 1 дек" for 2026-12-01. The names are in our texts: browsers such as
// Chromium ship without Macedonian and Albanian ones.
export const shortDate = (t: Translate, isoDate: string): string => {
  const date = new Date(`${isoDate}T00:00:00Z`);

  return `${listItem(t('dates.daysShort'), date.getUTCDay())}, ${String(date.getUTCDate())} ${listItem(t('dates.monthsShort'), date.getUTCMonth())}`;
};

export type SemesterProgress =
  | { days: number; kind: 'upcoming' }
  | {
      daysLeft: number;
      kind: 'running';
      percent: number;
      week: number;
      weeks: number;
    }
  | { kind: 'finished'; percent: 100 };

export const semesterProgress = (
  semester: Semester,
  today: string,
): SemesterProgress => {
  const start = dayNumber(semester.start);
  const end = dayNumber(semester.end);
  const now = dayNumber(today);

  if (now < start) {
    return { days: start - now, kind: 'upcoming' };
  }

  if (now > end) {
    return { kind: 'finished', percent: 100 };
  }

  return {
    daysLeft: end - now,
    kind: 'running',
    percent: Math.round(((now - start) / (end - start)) * 100),
    week: Math.floor((now - start) / 7) + 1,
    weeks: Math.ceil((end - start + 1) / 7),
  };
};
/* eslint-enable unicorn/prefer-temporal -- end of the date helpers. */

// The day as the timetable data names it, in the language of the page.
export const weekdayName = (t: Translate, day: Weekday): string =>
  listItem(t('dates.days'), (DAY_NUMBERS[day] + 6) % 7);

export const downloadCalendar = (contents: string, fileName: string): void => {
  const url = URL.createObjectURL(
    new Blob([contents], { type: 'text/calendar;charset=utf-8' }),
  );
  const link = document.createElement('a');

  link.href = url;
  link.download = fileName;
  link.click();
  // Released a moment later: some browsers cancel a download whose URL is revoked
  // in the same task as the click.
  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1_000);
};
