// The course card: a course's code, semester, credits, programs, teachers,
// channels on the Discord server and recordings page, with its weekly topics
// when the agent looked them up too.

import type { ChatWidget } from '@/lib/widgets';

import { WORD_CHAR, wordIndex } from '@/lib/word-match';

export type Course = CourseWidget & { topics?: readonly CourseWeek[] };

// A course role's channels; only students with the role can see them.
export type CourseChannels = {
  chat?: string;
  materials?: string;
  role: string;
};

// The course's page on the recordings site.
export type CourseRecordings = {
  count?: number;
  url: string;
};

export type CourseTopicsWidget = {
  code: string;
  type: 'courseTopics';
  weeks: readonly CourseWeek[];
};

export type CourseWeek = {
  exercise?: string;
  lecture?: string;
  week: number;
};

export type CourseWidget = {
  abbreviation?: string;
  accreditation?: string;
  assistants?: readonly string[];
  code?: string;
  credits?: number;
  discord?: readonly CourseChannels[];
  elective?: readonly string[];
  mandatory?: readonly string[];
  name: string;
  nameEn?: string;
  prerequisites?: string;
  professors?: readonly string[];
  recordings?: CourseRecordings;
  semester?: number;
  type: 'course';
};

const CODE_RE = /^[A-Z\d]{4,16}$/u;
const DISCORD_CHANNEL_RE =
  /^https:\/\/discord\.com\/channels\/810997107376914444\/\d{17,20}$/u;
const RECORDINGS_RE =
  /^https:\/\/recordings\.finki-hub\.com\/courses\/[a-z\d/-]+$/u;
const MAX_ROLES = 3;
const MAX_NAMES = 8;
const MAX_PROGRAMS = 16;
const MAX_WEEKS = 16;
const MAX_SHOWN = 2;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const text = (value: unknown, max: number): string | undefined => {
  if (typeof value !== 'string') {
    return undefined;
  }

  const trimmed = value.trim();

  return trimmed.length > 0 ? trimmed.slice(0, max) : undefined;
};

const texts = (
  value: unknown,
  max: number,
  limit: number,
): string[] | undefined => {
  if (!Array.isArray(value)) {
    return undefined;
  }

  const items = value
    .map((item) => text(item, max))
    .filter((item) => item !== undefined)
    .slice(0, limit);

  return items.length > 0 ? items : undefined;
};

// A whole number from 1 up to max.
const counting = (value: unknown, max: number): number | undefined =>
  typeof value === 'number' &&
  Number.isSafeInteger(value) &&
  value >= 1 &&
  value <= max
    ? value
    : undefined;

const courseCode = (value: unknown): string | undefined =>
  typeof value === 'string' && CODE_RE.test(value) ? value : undefined;

const discordChannel = (value: unknown): string | undefined =>
  typeof value === 'string' && DISCORD_CHANNEL_RE.test(value)
    ? value
    : undefined;

const toChannels = (value: unknown): CourseChannels | null => {
  if (!isRecord(value)) {
    return null;
  }

  const role = text(value['role'], 40);
  const chat = discordChannel(value['chat']);
  const materials = discordChannel(value['materials']);

  if (role === undefined || (chat === undefined && materials === undefined)) {
    return null;
  }

  return {
    role,
    ...(chat !== undefined && { chat }),
    ...(materials !== undefined && { materials }),
  };
};

const discordChannels = (value: unknown): CourseChannels[] | undefined => {
  if (!Array.isArray(value)) {
    return undefined;
  }

  const channels = value
    .slice(0, MAX_ROLES)
    .map(toChannels)
    .filter((entry) => entry !== null);

  return channels.length > 0 ? channels : undefined;
};

const courseRecordings = (value: unknown): CourseRecordings | undefined => {
  if (!isRecord(value)) {
    return undefined;
  }

  const url = value['url'];

  if (typeof url !== 'string' || !RECORDINGS_RE.test(url)) {
    return undefined;
  }

  const count = counting(value['count'], 1_000);

  return { url, ...(count !== undefined && { count }) };
};

// The course on courses.finki-hub.com, which opens it from its code or name.
export const courseListingUrl = (course: CourseWidget): string =>
  `https://courses.finki-hub.com/?course=${encodeURIComponent(course.code ?? course.name)}`;

export const toCourse = (
  value: Record<string, unknown>,
): CourseWidget | null => {
  const name = text(value['name'], 160);

  if (name === undefined) {
    return null;
  }

  const credits = value['credits'];
  const optional = {
    abbreviation: text(value['abbreviation'], 20),
    accreditation: text(value['accreditation'], 10),
    assistants: texts(value['assistants'], 120, MAX_NAMES),
    code: courseCode(value['code']),
    credits:
      typeof credits === 'number' && credits > 0 && credits <= 60
        ? credits
        : undefined,
    discord: discordChannels(value['discord']),
    elective: texts(value['elective'], 10, MAX_PROGRAMS),
    mandatory: texts(value['mandatory'], 10, MAX_PROGRAMS),
    nameEn: text(value['nameEn'], 160),
    prerequisites: text(value['prerequisites'], 300),
    professors: texts(value['professors'], 120, MAX_NAMES),
    recordings: courseRecordings(value['recordings']),
    semester: counting(value['semester'], 10),
  };

  return {
    name,
    type: 'course',
    ...Object.fromEntries(
      Object.entries(optional).filter(([, field]) => field !== undefined),
    ),
  };
};

const toWeek = (value: unknown): CourseWeek | null => {
  if (!isRecord(value)) {
    return null;
  }

  const week = counting(value['week'], 20);
  const lecture = text(value['lecture'], 200);
  const exercise = text(value['exercise'], 200);

  if (week === undefined || (lecture === undefined && exercise === undefined)) {
    return null;
  }

  return {
    week,
    ...(lecture !== undefined && { lecture }),
    ...(exercise !== undefined && { exercise }),
  };
};

export const toCourseTopics = (
  value: Record<string, unknown>,
): CourseTopicsWidget | null => {
  const code = courseCode(value['code']);
  const rawWeeks = value['weeks'];

  if (code === undefined || !Array.isArray(rawWeeks)) {
    return null;
  }

  const weeks = rawWeeks
    .slice(0, MAX_WEEKS)
    .map(toWeek)
    .filter((week) => week !== null);

  return weeks.length > 0 ? { code, type: 'courseTopics', weeks } : null;
};

// Abbreviations match only as written, since "МУ" is also the word "му".
const exactIndex = (passage: string, needle: string | undefined): number => {
  if (needle === undefined) {
    return -1;
  }

  for (
    let index = passage.indexOf(needle);
    index !== -1;
    index = passage.indexOf(needle, index + 1)
  ) {
    const before = passage.charAt(index - 1);
    const after = passage.charAt(index + needle.length);

    if (!WORD_CHAR.test(before) && !WORD_CHAR.test(after)) {
      return index;
    }
  }

  return -1;
};

const courseIndex = (passage: string, course: CourseWidget): number => {
  const found = [
    wordIndex(passage, course.name),
    wordIndex(passage, course.nameEn ?? ''),
    exactIndex(passage, course.abbreviation),
    exactIndex(passage, course.code),
  ].filter((index) => index !== -1);

  return found.length > 0 ? Math.min(...found) : -1;
};

// The courses the answer names (or, failing that, the question), in the order
// they come up, each with its weekly topics when they were looked up.
const collectCourses = (widgets: readonly ChatWidget[]) => {
  const topics = new Map<string, readonly CourseWeek[]>();
  const courses = new Map<string, CourseWidget>();

  for (const widget of widgets) {
    if (widget.type === 'courseTopics') {
      topics.set(widget.code, widget.weeks);
    } else if (widget.type === 'course') {
      // The agent may look a course up twice; the later lookup has the most fields.
      const key = widget.name.toLocaleLowerCase('mk');
      courses.set(key, { ...courses.get(key), ...widget });
    }
  }

  return { courses, topics };
};

export const selectCourses = (
  widgets: readonly ChatWidget[],
  { answer, question = '' }: { answer: string; question?: string },
): Course[] => {
  const { courses, topics } = collectCourses(widgets);
  const found: Array<{ course: Course; index: number }> = [];

  for (const course of courses.values()) {
    const inAnswer = courseIndex(answer, course);
    const inQuestion = inAnswer === -1 ? courseIndex(question, course) : -1;
    const index = inQuestion === -1 ? inAnswer : answer.length + inQuestion;
    const weeks =
      course.code === undefined ? undefined : topics.get(course.code);

    if (index !== -1) {
      found.push({
        course: weeks === undefined ? course : { ...course, topics: weeks },
        index,
      });
    }
  }

  return found
    .toSorted((a, b) => a.index - b.index)
    .slice(0, MAX_SHOWN)
    .map(({ course }) => course);
};
