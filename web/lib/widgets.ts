// Cards drawn next to an answer from structured tool results. The API checks them
// before sending, and they are checked again here because stored conversations
// and shared links replay whatever metadata was saved.

export const ANNOUNCEMENT_BOARDS = [
  'огласи',
  'настани',
  'работа и пракса',
] as const;

export type AnnouncementBoard = (typeof ANNOUNCEMENT_BOARDS)[number];

export type AnnouncementItem = {
  excerpt?: string;
  id: number;
  published?: string;
  title: string;
  url: string;
};

export type AnnouncementsWidget = {
  board: AnnouncementBoard;
  items: readonly AnnouncementItem[];
  type: 'announcements';
};

export const WEEKDAYS = [
  'Понеделник',
  'Вторник',
  'Среда',
  'Четврток',
  'Петок',
  'Сабота',
  'Недела',
] as const;

export type ChatWidget = AnnouncementsWidget | TimetableWidget;

export type TimetableEntry = {
  course: string;
  day: Weekday;
  ends: string;
  groups?: string;
  kind?: string;
  room?: string;
  staff: readonly string[];
  starts: string;
};

export type TimetableWidget = {
  end?: string;
  entries: readonly TimetableEntry[];
  start?: string;
  type: 'timetable';
};

export type Weekday = (typeof WEEKDAYS)[number];

// Room for an answer that searched the announcements many times.
const MAX_WIDGETS = 40;
const MAX_ITEMS = 5;
const MAX_ENTRIES = 40;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/u;
const TIME_RE = /^(?:[01]\d|2[0-3]):[0-5]\d$/u;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const text = (value: unknown, max: number): string | undefined => {
  if (typeof value !== 'string') {
    return undefined;
  }

  const trimmed = value.trim();

  return trimmed.length > 0 ? trimmed.slice(0, max) : undefined;
};

const date = (value: unknown): string | undefined =>
  typeof value === 'string' && DATE_RE.test(value) ? value : undefined;

const finkiUrl = (value: unknown): string | undefined => {
  if (typeof value !== 'string') {
    return undefined;
  }

  try {
    const url = new URL(value);
    const host = url.hostname.toLowerCase();

    return (url.protocol === 'https:' || url.protocol === 'http:') &&
      (host === 'finki.ukim.mk' || host.endsWith('.finki.ukim.mk'))
      ? url.href
      : undefined;
  } catch {
    return undefined;
  }
};

const toAnnouncementItem = (value: unknown): AnnouncementItem | null => {
  if (!isRecord(value) || typeof value['id'] !== 'number') {
    return null;
  }

  const title = text(value['title'], 300);
  const url = finkiUrl(value['url']);

  if (title === undefined || url === undefined) {
    return null;
  }

  const excerpt = text(value['excerpt'], 400);
  const published = date(value['published']);

  return {
    id: value['id'],
    title,
    url,
    ...(excerpt !== undefined && { excerpt }),
    ...(published !== undefined && { published }),
  };
};

const toAnnouncements = (
  value: Record<string, unknown>,
): AnnouncementsWidget | null => {
  const board = ANNOUNCEMENT_BOARDS.find((name) => name === value['board']);
  const rawItems = value['items'];

  if (board === undefined || !Array.isArray(rawItems)) {
    return null;
  }

  const items = rawItems
    .slice(0, MAX_ITEMS)
    .map(toAnnouncementItem)
    .filter((item) => item !== null);

  return items.length > 0 ? { board, items, type: 'announcements' } : null;
};

const toTimetableEntry = (value: unknown): null | TimetableEntry => {
  if (!isRecord(value)) {
    return null;
  }

  const course = text(value['course'], 200);
  const day = WEEKDAYS.find((name) => name === value['day']);
  const starts = value['starts'];
  const ends = value['ends'];

  if (
    course === undefined ||
    day === undefined ||
    typeof starts !== 'string' ||
    typeof ends !== 'string' ||
    !TIME_RE.test(starts) ||
    !TIME_RE.test(ends)
  ) {
    return null;
  }

  const staff = Array.isArray(value['staff'])
    ? value['staff']
        .map((name) => text(name, 120))
        .filter((name) => name !== undefined)
        .slice(0, 6)
    : [];
  const kind = text(value['kind'], 20);
  const room = text(value['room'], 80);
  const groups = text(value['groups'], 200);

  return {
    course,
    day,
    ends,
    staff,
    starts,
    ...(kind !== undefined && { kind }),
    ...(room !== undefined && { room }),
    ...(groups !== undefined && { groups }),
  };
};

const toTimetable = (
  value: Record<string, unknown>,
): null | TimetableWidget => {
  const rawEntries = value['entries'];

  if (!Array.isArray(rawEntries)) {
    return null;
  }

  const entries = rawEntries
    .slice(0, MAX_ENTRIES)
    .map(toTimetableEntry)
    .filter((entry) => entry !== null);
  const start = date(value['start']);
  const end = date(value['end']);
  const period = start !== undefined && end !== undefined && start <= end;

  return entries.length > 0
    ? { entries, type: 'timetable', ...(period && { end, start }) }
    : null;
};

export const parseWidget = (value: unknown): ChatWidget | null => {
  if (!isRecord(value)) {
    return null;
  }

  switch (value['type']) {
    case 'announcements':
      return toAnnouncements(value);
    case 'timetable':
      return toTimetable(value);
    default:
      return null;
  }
};

export const parseWidgets = (value: unknown): ChatWidget[] =>
  Array.isArray(value)
    ? value
        .slice(0, MAX_WIDGETS)
        .map(parseWidget)
        .filter((widget) => widget !== null)
    : [];

export type BoardAnnouncement = AnnouncementItem & { board: AnnouncementBoard };

const MAX_SHOWN = 4;

const WORD_CHAR = /[\p{Letter}\p{Number}]/u;

// The first place the answer contains the needle as a whole token, so `?p=2177`
// is not found inside `?p=21779`.
const tokenIndex = (answer: string, needle: string): number => {
  for (
    let index = answer.indexOf(needle);
    index !== -1;
    index = answer.indexOf(needle, index + 1)
  ) {
    const next = answer.charAt(index + needle.length);

    if (next === '' || !WORD_CHAR.test(next)) {
      return index;
    }
  }

  return -1;
};

const mentionIndex = (answer: string, item: AnnouncementItem): number => {
  const at = [item.url, `?p=${String(item.id)}`, item.title]
    .map((needle) => tokenIndex(answer, needle))
    .filter((index) => index !== -1);

  return at.length > 0 ? Math.min(...at) : -1;
};

// Only the announcements the answer links or names get a card, in the order it
// mentions them: the agent checks announcements on most questions, and a card for
// every one it looked at would bury the answer.
export const selectAnnouncements = (
  widgets: readonly ChatWidget[],
  answer: string,
): BoardAnnouncement[] => {
  const mentioned = new Map<
    string,
    { index: number; item: BoardAnnouncement }
  >();

  for (const widget of widgets) {
    if (widget.type !== 'announcements') {
      continue;
    }

    for (const item of widget.items) {
      const index = mentionIndex(answer, item);

      if (index !== -1 && !mentioned.has(item.url)) {
        mentioned.set(item.url, {
          index,
          item: { ...item, board: widget.board },
        });
      }
    }
  }

  return mentioned
    .values()
    .toArray()
    .toSorted((a, b) => a.index - b.index)
    .slice(0, MAX_SHOWN)
    .map(({ item }) => item);
};

// The agent sometimes repeats the same lookup; each timetable is shown once.
export const timetableWidgets = (
  widgets: readonly ChatWidget[],
): TimetableWidget[] => {
  const seen = new Set<string>();

  return widgets.filter((widget): widget is TimetableWidget => {
    if (widget.type !== 'timetable') {
      return false;
    }

    const key = JSON.stringify(widget);

    if (seen.has(key)) {
      return false;
    }

    seen.add(key);
    return true;
  });
};
