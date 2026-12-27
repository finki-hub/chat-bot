import { describe, expect, it } from 'vitest';

import type { TimetableWidget } from '@/lib/widgets';

import { kindLabel, timetableCalendar } from '@/lib/calendar';
import { translators } from '@/lib/i18n';

// eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
const NOW = new Date('2026-12-01T10:00:00Z');

const widget: TimetableWidget = {
  end: '2027-01-15',
  entries: [
    {
      course:
        'Компјутерски мрежи, безбедност; и уште многу долг наслов на предмет',
      day: 'Среда',
      ends: '11:45',
      groups: '2г-КН, 2г-КИ',
      kind: 'п',
      room: '203 (ТМФ)',
      staff: ['Дејан Спасов'],
      starts: '10:00',
    },
  ],
  // A Saturday, so the first Wednesday is four days later.
  start: '2026-10-10',
  type: 'timetable',
};

const unfold = (calendar: string): string => calendar.replaceAll('\r\n ', '');

describe('timetableCalendar', () => {
  it('repeats each class weekly from its first day until the semester ends', () => {
    const calendar = unfold(
      timetableCalendar(translators.mk, widget, NOW) ?? '',
    );

    expect(calendar).toContain('BEGIN:VTIMEZONE\r\nTZID:Europe/Skopje');
    expect(calendar).toContain('DTSTART;TZID=Europe/Skopje:20261014T100000');
    expect(calendar).toContain('DTEND;TZID=Europe/Skopje:20261014T114500');
    expect(calendar).toContain('RRULE:FREQ=WEEKLY;UNTIL=20270115T225959Z');
    expect(calendar).toContain('DTSTAMP:20261201T100000Z');
    expect(calendar).toContain('LOCATION:203 (ТМФ)');
    expect(calendar).toContain(
      String.raw`SUMMARY:Компјутерски мрежи\, безбедност\; и уште многу долг наслов на предмет (Предавања)`,
    );
    expect(calendar).toContain(
      String.raw`DESCRIPTION:Дејан Спасов\nГрупи: 2г-КН\, 2г-КИ`,
    );
  });

  it('leaves out the days without classes', () => {
    const calendar = unfold(
      timetableCalendar(translators.mk, {
        ...widget,
        daysOff: ['2027-01-06', '2027-01-07'],
      }) ?? '',
    );

    expect(calendar).toContain('EXDATE;TZID=Europe/Skopje:20270106T100000');
    expect(calendar).not.toContain('20270107');
  });

  it('keeps every line within 75 octets and ends lines with CRLF', () => {
    const calendar = timetableCalendar(translators.mk, widget, NOW) ?? '';
    const encoder = new TextEncoder();

    expect(calendar.endsWith('END:VCALENDAR\r\n')).toBe(true);

    for (const line of calendar.split('\r\n')) {
      expect(encoder.encode(line).length).toBeLessThanOrEqual(75);
    }
  });

  it('starts on the semester start when it falls on the class day', () => {
    const saturday = widget.entries.map((entry) => ({
      ...entry,
      day: 'Сабота' as const,
    }));
    const calendar = timetableCalendar(
      translators.mk,
      { ...widget, entries: saturday },
      NOW,
    );

    expect(calendar).toContain('DTSTART;TZID=Europe/Skopje:20261010T100000');
  });

  it('has no file without semester dates', () => {
    expect(
      timetableCalendar(
        translators.mk,
        { entries: widget.entries, type: 'timetable' },
        NOW,
      ),
    ).toBeNull();
  });
});

describe('kindLabel', () => {
  it('spells out known class kinds and keeps unknown ones', () => {
    expect(kindLabel(translators.mk, 'ав')).toBe('Аудиториски вежби');
    expect(kindLabel(translators.mk, 'к')).toBe('к');
    expect(kindLabel(translators.mk, undefined)).toBeUndefined();
  });
});
