import type { TimetableEntry, TimetableWidget, Weekday } from '@/lib/widgets';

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

const KIND_LABELS: Record<string, string> = {
  ав: 'Аудиториски вежби',
  лв: 'Лабораториски вежби',
  п: 'Предавања',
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

export const kindLabel = (kind: string | undefined): string | undefined =>
  kind === undefined ? undefined : (KIND_LABELS[kind] ?? kind);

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

const uid = (entry: TimetableEntry, index: number): string => {
  const key = [entry.course, entry.day, entry.starts, entry.room ?? ''].join(
    '|',
  );
  let hash = 0;

  for (const char of key) {
    hash = (hash * 31 + (char.codePointAt(0) ?? 0)) % 2_147_483_647;
  }

  return `${index}-${hash.toString(36)}@finki-hub.com`;
};

type EventInput = {
  entry: TimetableEntry;
  index: number;
  now: Date;
  period: { end: string; start: string };
};

const eventLines = ({ entry, index, now, period }: EventInput): string[] => {
  const day = compactDate(firstDate(period.start, entry.day));
  const kind = kindLabel(entry.kind);
  const summary =
    kind === undefined ? entry.course : `${entry.course} (${kind})`;
  const description = [
    entry.staff.length > 0 ? entry.staff.join(', ') : undefined,
    entry.groups === undefined ? undefined : `Групи: ${entry.groups}`,
  ].filter((line) => line !== undefined);

  return [
    'BEGIN:VEVENT',
    `UID:${uid(entry, index)}`,
    `DTSTAMP:${stamp(now)}`,
    `DTSTART;TZID=Europe/Skopje:${day}T${compactTime(entry.starts)}`,
    `DTEND;TZID=Europe/Skopje:${day}T${compactTime(entry.ends)}`,
    // UNTIL must be in UTC; 22:59:59Z is the last second of the day in winter time.
    `RRULE:FREQ=WEEKLY;UNTIL=${compactDate(period.end)}T225959Z`,
    `SUMMARY:${escapeText(summary)}`,
    ...(entry.room === undefined ? [] : [`LOCATION:${escapeText(entry.room)}`]),
    ...(description.length === 0
      ? []
      : [`DESCRIPTION:${escapeText(description.join('\n'))}`]),
    'END:VEVENT',
  ];
};

// An iCalendar file with each class as a weekly event for the semester, or null
// when the timetable has no semester dates to repeat within.
export const timetableCalendar = (
  widget: TimetableWidget,
  now: Date = new Date(),
): null | string => {
  const { end, start } = widget;

  if (start === undefined || end === undefined) {
    return null;
  }

  const lines = [
    'BEGIN:VCALENDAR',
    'VERSION:2.0',
    'PRODID:-//ФИНКИ Хаб//Распоред//MK',
    'CALSCALE:GREGORIAN',
    'METHOD:PUBLISH',
    ...SKOPJE_ZONE,
    ...widget.entries.flatMap((entry, index) =>
      eventLines({ entry, index, now, period: { end, start } }),
    ),
    'END:VCALENDAR',
  ];

  return `${lines.map(fold).join('\r\n')}\r\n`;
};
/* eslint-enable unicorn/prefer-temporal -- end of the date helpers. */
