import { describe, expect, it } from 'vitest';

import {
  type AnnouncementsWidget,
  type ChatWidget,
  parseWidget,
  parseWidgets,
  selectAnnouncements,
  timetableWidgets,
} from '@/lib/widgets';

const item = (id: number, url = `https://finki.ukim.mk/?p=${id}`) => ({
  id,
  published: '2026-11-03',
  title: `Оглас ${id}`,
  url,
});

const search = (...ids: number[]): AnnouncementsWidget => ({
  board: 'огласи',
  items: ids.map((id) => item(id)),
  type: 'announcements',
});

describe('parseWidget', () => {
  it('keeps a valid announcement widget', () => {
    expect(
      parseWidget({
        ...search(1),
        items: [{ ...item(1), excerpt: '  Рок  ' }],
      }),
    ).toStrictEqual({
      board: 'огласи',
      items: [{ ...item(1), excerpt: 'Рок' }],
      type: 'announcements',
    });
  });

  it('drops announcements with foreign or unsafe links and unknown boards', () => {
    expect(
      parseWidget({
        ...search(),
        items: [
          item(1, 'https://evil.example/'),
          item(2, ['javascript', 'alert(1)'].join(':')),
          item(3, 'https://finki.ukim.mk.evil.example/'),
        ],
      }),
    ).toBeNull();
    expect(parseWidget({ ...search(1), board: 'друго' })).toBeNull();
  });

  it('keeps valid timetable entries and only a consistent period', () => {
    const widget = parseWidget({
      daysOff: ['2027-01-07', '2027-13-01', 5],
      end: '2027-01-15',
      entries: [
        {
          course: 'ОС',
          day: 'Среда',
          ends: '11:45',
          staff: ['А', 5],
          starts: '10:00',
        },
        {
          course: 'ОС',
          day: 'Funday',
          ends: '11:45',
          staff: [],
          starts: '10:00',
        },
        {
          course: 'ОС',
          day: 'Среда',
          ends: '24:00',
          staff: [],
          starts: '10:00',
        },
      ],
      start: '2026-10-10',
      type: 'timetable',
    });

    expect(widget).toStrictEqual({
      daysOff: ['2027-01-07'],
      end: '2027-01-15',
      entries: [
        {
          course: 'ОС',
          day: 'Среда',
          ends: '11:45',
          staff: ['А'],
          starts: '10:00',
        },
      ],
      start: '2026-10-10',
      type: 'timetable',
    });
    expect(
      parseWidget({
        end: '2026-01-01',
        entries: [
          { course: 'ОС', day: 'Среда', ends: '11:45', starts: '10:00' },
        ],
        start: '2026-10-10',
        type: 'timetable',
      }),
    ).not.toHaveProperty('start');
  });

  it('ignores unknown widgets and non-arrays', () => {
    expect(parseWidget({ type: 'chart' })).toBeNull();
    expect(parseWidgets('нешто')).toStrictEqual([]);
    expect(parseWidgets([{ type: 'chart' }, search(1)])).toHaveLength(1);
  });
});

describe('selectAnnouncements', () => {
  it('keeps only the announcements the answer links or names, in its order', () => {
    const answer = [
      'Прво провери го [огласот](https://finki.ukim.mk/?p=4),',
      'потоа „Оглас 2“ и https://finki.ukim.mk/?p=9.',
    ].join(' ');

    expect(
      selectAnnouncements([search(1, 2), search(4, 9)], answer).map(
        (a) => a.id,
      ),
    ).toStrictEqual([4, 2, 9]);
  });

  it('keeps each announcement once with the board it came from', () => {
    const events: AnnouncementsWidget = { ...search(5), board: 'настани' };

    expect(
      selectAnnouncements(
        [events, search(5, 6)],
        'https://finki.ukim.mk/?p=5 и https://finki.ukim.mk/?p=6',
      ).map((a) => [a.id, a.board]),
    ).toStrictEqual([
      [5, 'настани'],
      [6, 'огласи'],
    ]);
  });

  it('does not mistake a longer announcement number for a shorter one', () => {
    expect(
      selectAnnouncements(
        [search(2_177, 21_779, 3)],
        'Види https://finki.ukim.mk/?p=21779 и https://finki.ukim.mk/?p=3',
      ).map((a) => a.id),
    ).toStrictEqual([21_779, 3]);
  });

  it('finds announcements from any of many searches', () => {
    const searches = Array.from({ length: 20 }, (_, index) =>
      search(index + 1),
    );

    expect(
      selectAnnouncements(
        parseWidgets(searches),
        'https://finki.ukim.mk/?p=20 https://finki.ukim.mk/?p=1',
      ).map((a) => a.id),
    ).toStrictEqual([20, 1]);
  });

  it('leaves a single linked announcement to the answer’s own link', () => {
    expect(
      selectAnnouncements([search(1, 2)], 'Види https://finki.ukim.mk/?p=1.'),
    ).toStrictEqual([]);
    expect(
      selectAnnouncements([search(1, 2)], 'Види го „Оглас 1“.').map(
        (a) => a.id,
      ),
    ).toStrictEqual([1]);
  });

  it('shows nothing when the answer mentions no announcement', () => {
    expect(
      selectAnnouncements([search(1, 2, 3)], 'Рокот е до петок.'),
    ).toStrictEqual([]);
  });
});

describe('timetableWidgets', () => {
  it('shows a repeated timetable once', () => {
    const timetable: ChatWidget = {
      entries: [
        {
          course: 'ОС',
          day: 'Среда',
          ends: '11:45',
          staff: [],
          starts: '10:00',
        },
      ],
      type: 'timetable',
    };

    expect(
      timetableWidgets([timetable, search(1), { ...timetable }]),
    ).toHaveLength(1);
  });
});
