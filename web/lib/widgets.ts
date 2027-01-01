// Cards drawn next to an answer from structured tool results. The API checks them
// before sending, and they are checked again here because stored conversations
// and shared links replay whatever metadata was saved.

import { amountText } from '@/lib/amount-text';
import {
  answerDates,
  answerDays,
  dayMentions,
  mentionsDate,
} from '@/lib/answer-dates';
import { linksIn, normalizeLink } from '@/lib/answer-links';
import { meetingUrl, offsetTime } from '@/lib/consultation-fields';
import {
  type CourseTopicsWidget,
  type CourseWidget,
  toCourse,
  toCourseTopics,
} from '@/lib/course-widget';
import { type Translate, translators } from '@/lib/i18n';
import { feeNames } from '@/lib/locales/fee-names';
import { lowerCase, WORD_CHAR, wordIndex, wordPattern } from '@/lib/word-match';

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

export type ChatWidget =
  | AnnouncementsWidget
  | ConsultationsWidget
  | CourseTopicsWidget
  | CourseWidget
  | ExamSessionsWidget
  | ExamsWidget
  | PaymentsWidget
  | RoomsWidget
  | SemesterWidget
  | StaffWidget
  | TimetableWidget;

export type ConsultationSlot = {
  date: string;
  day: Weekday;
  ends: string;
  // The online meeting's link.
  link?: string;
  place?: string;
  starts: string;
};

export type ConsultationsWidget = {
  name: string;
  slots: readonly ConsultationSlot[];
  type: 'consultations';
  // When the slots were read, only when the consultations page was down and
  // these are the last ones read.
  updatedAt?: string;
};

// Participation per credit, for a kind of study; the page takes &credits= too.
export type CreditPrice = { label: string; price: number; url: string };

export type Exam = {
  // The codes of the buildings its rooms are in ("ТМФ").
  buildings?: readonly string[];
  // The names of its courses, when the title is not just the one name.
  courses?: readonly string[];
  // The English names of its courses.
  coursesEn?: readonly string[];
  date: string;
  ends?: string;
  // Known only when the exams were looked up for a program.
  mandatory?: boolean;
  // By the names on their doors ("лаб. 138, 200аб").
  rooms?: string;
  session: string;
  starts?: string;
  title: string;
};

export type ExamSession = {
  ends: string;
  // The session as its schedule names it, "2026/2027 Јануари".
  session: string;
  starts: string;
  // The schedule, once it is published.
  url?: string;
};

export type ExamSessionsWidget = {
  items: readonly ExamSession[];
  type: 'examSessions';
};

export type ExamsWidget = {
  // The course the exams were looked up for, when it was one course.
  course?: string;
  items: readonly Exam[];
  type: 'exams';
};

export type Payment = {
  // Where the budget user's account is ("ФИНКИ: 160016170078813").
  account?: string;
  amount?: number;
  // How the amount is worked out, when there is no fixed one.
  amountNote?: string;
  creditPrices?: readonly CreditPrice[];
  group?: string;
  // "1000 ден. × Број на испити": the amount is per item.
  perItem?: string;
  programme?: string;
  purposeCode?: string;
  revenueCode: string;
  title: string;
  // The fee's page on payments.finki-hub.com, which fills in the order.
  url: string;
  variants?: readonly PaymentVariant[];
  when?: string;
};

export type PaymentsWidget = {
  items: readonly Payment[];
  payee: string;
  type: 'payments';
};

export type PaymentVariant = {
  amount?: number;
  // The credits its amount is worked out for.
  credits?: number;
  label: string;
  // The fee's page with this variant chosen.
  url?: string;
};

export type Room = {
  booking?: string;
  building?: string;
  capacity?: number;
  directions?: string;
  floor?: string;
  kind?: string;
  name: string;
  // The classes held in the room, on the timetables site.
  timetable?: string;
};

export type RoomsWidget = {
  rooms: readonly Room[];
  type: 'rooms';
};

export type Semester = {
  end: string;
  enrollmentEnd?: string;
  enrollmentStart?: string;
  kind: 'SUMMER' | 'WINTER';
  start: string;
  year: string;
};

export type SemesterWidget = {
  semesters: readonly Semester[];
  type: 'semester';
};

export type StaffWidget = {
  consultations?: string;
  email?: string;
  institute?: string;
  name: string;
  office?: string;
  photo?: string;
  position?: string;
  profile?: string;
  // The person's classes, on the timetables site.
  timetable?: string;
  title?: string;
  type: 'staff';
};

export type TimetableEntry = {
  course: string;
  courseEn?: string;
  day: Weekday;
  ends: string;
  groups?: string;
  kind?: string;
  room?: string;
  staff: readonly string[];
  starts: string;
};

export type TimetableWidget = {
  // The coming days the classes are not held on.
  daysOff?: readonly string[];
  end?: string;
  entries: readonly TimetableEntry[];
  start?: string;
  type: 'timetable';
};

// Readers of the other languages see the English names of the courses.
export const courseTitle = (
  t: Translate,
  { course, courseEn = course }: TimetableEntry,
): string => (t === translators.mk ? course : courseEn);

export const examTitle = (
  t: Translate,
  { coursesEn = [], title }: Exam,
): string =>
  t === translators.mk || coursesEn.length === 0
    ? title
    : coursesEn.join(' / ');

export type Weekday = (typeof WEEKDAYS)[number];

// Room for an answer that searched the announcements many times.
const MAX_WIDGETS = 40;
const MAX_ITEMS = 5;
const MAX_ENTRIES = 40;
const MAX_DAYS_OFF = 40;
const MAX_SLOTS = 10;
const MAX_ROOMS = 10;
const MAX_SHOWN_ROOMS = 3;
const EMAIL_RE = /^[\w.-]+@finki\.ukim\.mk$/u;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/u;
const TIME_RE = /^(?:[01]\d|2[0-3]):[0-5]\d$/u;

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

type Defined<T> = { [K in keyof T]?: Exclude<T[K], undefined> };

// The fields that are set, so optional properties are left out rather than undefined.
const defined = <T extends Record<string, unknown>>(fields: T): Defined<T> =>
  Object.fromEntries(
    Object.entries(fields).filter(([, field]) => field !== undefined),
  ) as Defined<T>;

const text = (value: unknown, max: number): string | undefined => {
  if (typeof value !== 'string') {
    return undefined;
  }

  const trimmed = value.trim();

  return trimmed.length > 0 ? trimmed.slice(0, max) : undefined;
};

// A real calendar day: 2026-13-45 has the right shape but no date.
const date = (value: unknown): string | undefined => {
  if (typeof value !== 'string' || !DATE_RE.test(value)) {
    return undefined;
  }

  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  const parsed = new Date(`${value}T00:00:00Z`);

  return !Number.isNaN(parsed.getTime()) &&
    parsed.toISOString().slice(0, 10) === value
    ? value
    : undefined;
};

const TIMETABLE_PAGE_RE =
  /^https:\/\/timetables\.finki-hub\.com\/\?view=(?:classroom|teacher)&entity=[\w%.~-]+$/u;

const timetablePage = (value: unknown): string | undefined =>
  typeof value === 'string' && TIMETABLE_PAGE_RE.test(value)
    ? value
    : undefined;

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
  const courseEn = text(value['courseEn'], 200);
  const kind = text(value['kind'], 20);
  const room = text(value['room'], 80);
  const groups = text(value['groups'], 200);

  return {
    course,
    day,
    ends,
    staff,
    starts,
    ...(courseEn !== undefined && { courseEn }),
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
  const rawDaysOff = value['daysOff'];
  const daysOff = Array.isArray(rawDaysOff)
    ? rawDaysOff
        .slice(0, MAX_DAYS_OFF)
        .map(date)
        .filter((day) => day !== undefined)
    : [];

  return entries.length > 0
    ? {
        entries,
        type: 'timetable',
        ...(period && { end, start }),
        ...(period && daysOff.length > 0 && { daysOff }),
      }
    : null;
};

// Only the uploads folder next.config.ts lets the image optimizer fetch from;
// any other address would make the image fail to render.
export const photoUrl = (value: unknown): string | undefined => {
  const url = finkiUrl(value);

  if (url === undefined) {
    return undefined;
  }

  const { hostname, pathname, protocol } = new URL(url);

  return protocol === 'https:' &&
    hostname === 'finki.ukim.mk' &&
    pathname.startsWith('/wp-content/uploads/')
    ? url
    : undefined;
};

const toStaff = (value: Record<string, unknown>): null | StaffWidget => {
  const name = text(value['name'], 120);

  if (name === undefined) {
    return null;
  }

  const email = text(value['email'], 120);
  const optional = {
    consultations: finkiUrl(value['consultations']),
    email: email !== undefined && EMAIL_RE.test(email) ? email : undefined,
    institute: text(value['institute'], 120),
    office: text(value['office'], 40),
    photo: photoUrl(value['photo']),
    position: text(value['position'], 80),
    profile: finkiUrl(value['profile']),
    timetable: timetablePage(value['timetable']),
    title: text(value['title'], 40),
  };

  return {
    name,
    type: 'staff',
    ...defined(optional),
  };
};

const toSlot = (value: unknown): ConsultationSlot | null => {
  if (!isRecord(value)) {
    return null;
  }

  const slotDate = date(value['date']);
  const day = WEEKDAYS.find((name) => name === value['day']);
  const { ends, starts } = value;

  if (
    slotDate === undefined ||
    day === undefined ||
    typeof starts !== 'string' ||
    typeof ends !== 'string' ||
    !TIME_RE.test(starts) ||
    !TIME_RE.test(ends)
  ) {
    return null;
  }

  const place = text(value['place'], 80);
  const link = meetingUrl(value['link']);

  return {
    date: slotDate,
    day,
    ends,
    starts,
    ...(link !== undefined && { link }),
    ...(place !== undefined && { place }),
  };
};

const toConsultations = (
  value: Record<string, unknown>,
): ConsultationsWidget | null => {
  const name = text(value['name'], 120);
  const rawSlots = value['slots'];

  if (name === undefined || !Array.isArray(rawSlots)) {
    return null;
  }

  const slots = rawSlots
    .slice(0, MAX_SLOTS)
    .map(toSlot)
    .filter((slot) => slot !== null);

  const updatedAt = offsetTime(value['updatedAt']);

  return slots.length > 0
    ? {
        name,
        slots,
        type: 'consultations',
        ...(updatedAt !== undefined && { updatedAt }),
      }
    : null;
};

const toRoom = (value: unknown): null | Room => {
  if (!isRecord(value)) {
    return null;
  }

  const name = text(value['name'], 40);

  if (name === undefined) {
    return null;
  }

  const capacity = value['capacity'];
  const optional = {
    booking: finkiUrl(value['booking']),
    building: text(value['building'], 40),
    capacity:
      typeof capacity === 'number' &&
      Number.isSafeInteger(capacity) &&
      capacity > 0
        ? capacity
        : undefined,
    directions: text(value['directions'], 300),
    floor: text(value['floor'], 10),
    kind: text(value['kind'], 40),
    timetable: timetablePage(value['timetable']),
  };

  return {
    name,
    ...defined(optional),
  };
};

const PAYMENT_CHOICE_RE =
  /^https:\/\/payments\.finki-hub\.com\/[\da-z-]+\/\?choice=[\da-z-]+$/u;
const PAYMENT_PAGE_RE = /^https:\/\/payments\.finki-hub\.com\/[\da-z-]+\/$/u;
const PAYMENT_CODE_RE = /^[\dA-Z]{2,8}$/u;
const MAX_PAYMENTS = 20;
const MAX_VARIANTS = 12;

const amountOf = (value: unknown): number | undefined =>
  typeof value === 'number' && Number.isFinite(value) && value > 0
    ? value
    : undefined;

const paymentCode = (value: unknown): string | undefined =>
  typeof value === 'string' && PAYMENT_CODE_RE.test(value) ? value : undefined;

const toPaymentVariant = (value: unknown): null | PaymentVariant => {
  if (!isRecord(value)) {
    return null;
  }

  const label = text(value['label'], 60);
  const url = value['url'];

  return label === undefined
    ? null
    : {
        label,
        ...defined({
          amount: amountOf(value['amount']),
          url:
            typeof url === 'string' && PAYMENT_CHOICE_RE.test(url)
              ? url
              : undefined,
        }),
      };
};

const toCreditPrice = (value: unknown): CreditPrice | null => {
  if (!isRecord(value)) {
    return null;
  }

  const label = text(value['label'], 60);
  const price = amountOf(value['price']);
  const url = value['url'];

  return label !== undefined &&
    price !== undefined &&
    typeof url === 'string' &&
    PAYMENT_CHOICE_RE.test(url)
    ? { label, price, url }
    : null;
};

const toPayment = (value: unknown): null | Payment => {
  if (!isRecord(value)) {
    return null;
  }

  const title = text(value['title'], 80);
  const revenueCode = paymentCode(value['revenueCode']);
  const url = value['url'];

  if (
    title === undefined ||
    revenueCode === undefined ||
    typeof url !== 'string' ||
    !PAYMENT_PAGE_RE.test(url)
  ) {
    return null;
  }

  const variants = Array.isArray(value['variants'])
    ? value['variants']
        .slice(0, MAX_VARIANTS)
        .map(toPaymentVariant)
        .filter((variant) => variant !== null)
    : [];

  const creditPrices = Array.isArray(value['creditPrices'])
    ? value['creditPrices']
        .slice(0, MAX_VARIANTS)
        .map(toCreditPrice)
        .filter((price) => price !== null)
    : [];

  return {
    revenueCode,
    title,
    url,
    ...defined({
      account: text(value['account'], 80),
      amount: amountOf(value['amount']),
      amountNote: text(value['amountNote'], 200),
      creditPrices: creditPrices.length > 0 ? creditPrices : undefined,
      group: text(value['group'], 60),
      perItem: text(value['perItem'], 80),
      programme: paymentCode(value['programme']),
      purposeCode: text(value['purposeCode'], 20),
      variants: variants.length > 0 ? variants : undefined,
      when: text(value['when'], 60),
    }),
  };
};

const toPayments = (value: Record<string, unknown>): null | PaymentsWidget => {
  const payee = text(value['payee'], 120);
  const items = Array.isArray(value['items'])
    ? value['items']
        .slice(0, MAX_PAYMENTS)
        .map(toPayment)
        .filter((payment) => payment !== null)
    : [];

  return payee === undefined || items.length === 0
    ? null
    : { items, payee, type: 'payments' };
};

const MAX_EXAM_SESSIONS = 8;
const EXAM_SCHEDULE_RE =
  /^https:\/\/data\.finki-hub\.com\/exam-sessions\/[\da-z-]+$/u;

const toExamSession = (value: unknown): ExamSession | null => {
  if (!isRecord(value)) {
    return null;
  }

  const session = text(value['session'], 60);
  const starts = date(value['starts']);
  const ends = date(value['ends']);

  if (
    session === undefined ||
    starts === undefined ||
    ends === undefined ||
    starts > ends
  ) {
    return null;
  }

  const url = value['url'];

  return {
    ends,
    session,
    starts,
    ...(typeof url === 'string' && EXAM_SCHEDULE_RE.test(url) && { url }),
  };
};

const toExamSessions = (
  value: Record<string, unknown>,
): ExamSessionsWidget | null => {
  const items = Array.isArray(value['items'])
    ? value['items']
        .slice(0, MAX_EXAM_SESSIONS)
        .map(toExamSession)
        .filter((item) => item !== null)
    : [];

  return items.length > 0 ? { items, type: 'examSessions' } : null;
};

const MAX_EXAMS = 30;
const MAX_EXAM_BUILDINGS = 6;
const MAX_EXAM_COURSES = 8;

const time = (value: unknown): string | undefined =>
  typeof value === 'string' && TIME_RE.test(value) ? value : undefined;

const toExam = (value: unknown): Exam | null => {
  if (!isRecord(value)) {
    return null;
  }

  const day = date(value['date']);
  const session = text(value['session'], 60);
  const title = text(value['title'], 120);

  if (day === undefined || session === undefined || title === undefined) {
    return null;
  }

  const starts = time(value['starts']);
  const ends = time(value['ends']);
  const list = (entries: unknown, count: number, length: number) => {
    const found = Array.isArray(entries)
      ? entries
          .slice(0, count)
          .map((entry) => text(entry, length))
          .filter((entry) => entry !== undefined)
      : [];

    return found.length > 0 ? found : undefined;
  };

  return {
    date: day,
    session,
    title,
    ...defined({
      buildings: list(value['buildings'], MAX_EXAM_BUILDINGS, 40),
      courses: list(value['courses'], MAX_EXAM_COURSES, 120),
      coursesEn: list(value['coursesEn'], MAX_EXAM_COURSES, 160),
      ends:
        starts !== undefined && ends !== undefined && starts < ends
          ? ends
          : undefined,
      mandatory:
        typeof value['mandatory'] === 'boolean'
          ? value['mandatory']
          : undefined,
      rooms: text(value['rooms'], 200),
      starts,
    }),
  };
};

const toExams = (value: Record<string, unknown>): ExamsWidget | null => {
  const items = Array.isArray(value['items'])
    ? value['items']
        .slice(0, MAX_EXAMS)
        .map(toExam)
        .filter((item) => item !== null)
    : [];

  return items.length > 0
    ? {
        items,
        type: 'exams',
        ...defined({ course: text(value['course'], 120) }),
      }
    : null;
};

const toRooms = (value: Record<string, unknown>): null | RoomsWidget => {
  const rawRooms = value['rooms'];

  if (!Array.isArray(rawRooms)) {
    return null;
  }

  const rooms = rawRooms
    .slice(0, MAX_ROOMS)
    .map(toRoom)
    .filter((room) => room !== null);

  return rooms.length > 0 ? { rooms, type: 'rooms' } : null;
};

const toSemester = (value: unknown): null | Semester => {
  if (!isRecord(value)) {
    return null;
  }

  const year = text(value['year'], 10);
  const kind = value['kind'];
  const start = date(value['start']);
  const end = date(value['end']);

  if (
    year === undefined ||
    start === undefined ||
    end === undefined ||
    (kind !== 'WINTER' && kind !== 'SUMMER') ||
    start >= end
  ) {
    return null;
  }

  const enrollmentStart = date(value['enrollmentStart']);
  const enrollmentEnd = date(value['enrollmentEnd']);
  const enrollment =
    enrollmentStart !== undefined &&
    enrollmentEnd !== undefined &&
    enrollmentStart <= enrollmentEnd;

  return {
    end,
    kind,
    start,
    year,
    ...(enrollment && { enrollmentEnd, enrollmentStart }),
  };
};

const toSemesters = (value: Record<string, unknown>): null | SemesterWidget => {
  const rawSemesters = value['semesters'];

  if (!Array.isArray(rawSemesters)) {
    return null;
  }

  const semesters = rawSemesters
    .slice(0, 2)
    .map(toSemester)
    .filter((semester) => semester !== null);

  return semesters.length > 0 ? { semesters, type: 'semester' } : null;
};

export const parseWidget = (value: unknown): ChatWidget | null => {
  if (!isRecord(value)) {
    return null;
  }

  switch (value['type']) {
    case 'announcements':
      return toAnnouncements(value);
    case 'consultations':
      return toConsultations(value);
    case 'course':
      return toCourse(value);
    case 'courseTopics':
      return toCourseTopics(value);
    case 'exams':
      return toExams(value);
    case 'examSessions':
      return toExamSessions(value);
    case 'payments':
      return toPayments(value);
    case 'rooms':
      return toRooms(value);
    case 'semester':
      return toSemesters(value);
    case 'staff':
      return toStaff(value);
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

// The items the answer mentions, in the order it mentions them.
const byMention = <T>(
  found: Map<string, { index: number; item: T }>,
  max: number,
): T[] =>
  found
    .values()
    .toArray()
    .toSorted((a, b) => a.index - b.index)
    .slice(0, max)
    .map(({ item }) => item);

export type BoardAnnouncement = AnnouncementItem & { board: AnnouncementBoard };

const MAX_SHOWN = 4;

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

  // One announcement the answer links is already there; the cards are for
  // answers that go through several, or name one without its link.
  const [only] = mentioned.size === 1 ? mentioned.values().toArray() : [];
  return only !== undefined && linksIn(answer).has(normalizeLink(only.item.url))
    ? []
    : byMention(mentioned, MAX_SHOWN);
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

export type Person = {
  consultations?: ConsultationsWidget;
  name: string;
  staff?: StaffWidget;
};

const MAX_PEOPLE = 2;
const WHITESPACE = /\s+/u;

const nameKey = (name: string): string =>
  name.toLocaleLowerCase('mk').split(WHITESPACE).filter(Boolean).join(' ');

// Every word after the first name, so a double surname such as "Мадевска
// Богданова" is found by either part, even when the answer spells the other one
// differently.
const surnamesOf = (name: string): string[] =>
  name
    .toLocaleLowerCase('mk')
    .split(WHITESPACE)
    .filter(Boolean)
    .slice(1)
    .filter((surname) => surname.length >= 3);

// Macedonian Cyrillic in the plain Latin spelling English answers and Latin-typed
// questions use, as in "Joksimoski"; letters with diacritics fold to the same form,
// Albanian and Turkish ones included.
const LATIN: Readonly<Record<string, string>> = {
  ć: 'kj',
  č: 'ch',
  ç: 'ch',
  đ: 'gj',
  ë: 'e',
  ǵ: 'gj',
  ḱ: 'kj',
  š: 'sh',
  ş: 'sh',
  ž: 'zh',
  а: 'a',
  б: 'b',
  в: 'v',
  г: 'g',
  ѓ: 'gj',
  д: 'd',
  е: 'e',
  ж: 'zh',
  з: 'z',
  ѕ: 'dz',
  и: 'i',
  ј: 'j',
  к: 'k',
  ќ: 'kj',
  л: 'l',
  љ: 'lj',
  м: 'm',
  н: 'n',
  њ: 'nj',
  о: 'o',
  п: 'p',
  р: 'r',
  с: 's',
  т: 't',
  у: 'u',
  ф: 'f',
  х: 'h',
  ц: 'c',
  ч: 'ch',
  џ: 'dzh',
  ш: 'sh',
};

const toLatin = (value: string): string =>
  Array.from(value.toLocaleLowerCase('mk'), (char) => LATIN[char] ?? char).join(
    '',
  );

const nameIndex = (
  passage: string,
  name: string,
  sharedSurnames: ReadonlySet<string>,
): number => {
  const full = wordIndex(passage, name);

  if (full !== -1) {
    return full;
  }

  const found = surnamesOf(name)
    .filter((surname) => !sharedSurnames.has(surname))
    .map((surname) => wordIndex(passage, surname))
    .filter((index) => index !== -1);

  return found.length === 0 ? -1 : Math.min(...found);
};

// The text names a person in full, or by a surname no other looked-up person
// shares, as in "проф. Јоксимоски" or "Professor Joksimoski".
const personIndex = (
  passage: string,
  name: string,
  sharedSurnames: ReadonlySet<string>,
): number => {
  const cyrillic = nameIndex(passage, name, sharedSurnames);

  if (cyrillic !== -1) {
    return cyrillic;
  }

  const latinShared = new Set(sharedSurnames.values().map(toLatin));

  return nameIndex(toLatin(passage), toLatin(name), latinShared);
};

const mergeSlots = (
  first: readonly ConsultationSlot[],
  second: readonly ConsultationSlot[],
): ConsultationSlot[] => {
  const slots = new Map<string, ConsultationSlot>();

  for (const slot of [...first, ...second]) {
    slots.set(`${slot.date}|${slot.starts}|${slot.place ?? ''}`, slot);
  }

  return slots
    .values()
    .toArray()
    .toSorted(
      // ISO dates and HH:MM times sort as plain strings.
      (a, b) =>
        Number(a.date > b.date) - Number(a.date < b.date) ||
        Number(a.starts > b.starts) - Number(a.starts < b.starts),
    );
};

// A staff member's contact card and their consultation times from today on, joined
// by name, for the people the answer talks about. Answers often leave out the name
// the student asked about ("Консултациите се во вторник"), so the question counts
// too, after anyone the answer names.
const collectPeople = (
  widgets: readonly ChatWidget[],
  today: string,
  now: string | undefined,
): Map<string, Person> => {
  const people = new Map<string, Person>();

  for (const widget of widgets) {
    if (widget.type !== 'staff' && widget.type !== 'consultations') {
      continue;
    }

    const key = nameKey(widget.name);
    const person = people.get(key) ?? { name: widget.name };

    if (widget.type === 'staff') {
      people.set(key, { ...person, name: widget.name, staff: widget });
      continue;
    }

    // A slot that already ended today is gone; dates and HH:MM times sort as strings.
    const slots = widget.slots.filter((slot) =>
      now === undefined
        ? slot.date >= today
        : `${slot.date}T${slot.ends}` > now,
    );

    if (slots.length === 0) {
      continue;
    }

    // The agent may look the times up twice, with different tools.
    const merged = mergeSlots(person.consultations?.slots ?? [], slots);

    people.set(key, {
      ...person,
      consultations: { ...widget, slots: merged },
    });
  }

  return people;
};

const sharedSurnamesOf = (people: Iterable<Person>): Set<string> => {
  const counts = new Map<string, number>();

  for (const person of people) {
    const surnames = new Set(surnamesOf(person.name));

    for (const surname of surnames) {
      counts.set(surname, (counts.get(surname) ?? 0) + 1);
    }
  }

  return new Set(
    counts
      .entries()
      .filter(([, count]) => count > 1)
      .map(([surname]) => surname),
  );
};

export type PeopleContext = {
  answer: string;
  // YYYY-MM-DDTHH:MM; when known, slots that ended earlier today are left out.
  now?: string;
  question?: string;
  today: string;
};

export const selectPeople = (
  widgets: readonly ChatWidget[],
  { answer, now, question = '', today }: PeopleContext,
): Person[] => {
  const people = collectPeople(widgets, today, now);
  const shared = sharedSurnamesOf(people.values());
  const found = new Map<string, { index: number; item: Person }>();

  for (const [key, person] of people) {
    const inAnswer = personIndex(answer, person.name, shared);
    const inQuestion =
      inAnswer === -1 ? personIndex(question, person.name, shared) : -1;
    const index = inQuestion === -1 ? inAnswer : answer.length + inQuestion;

    if (index !== -1) {
      found.set(key, { index, item: person });
    }
  }

  return byMention(found, MAX_PEOPLE);
};

// Rooms with a name of their own, as answers in the other languages call them.
const ROOM_NAMES: Readonly<Record<string, readonly string[]>> = {
  Амфитеатар: [
    'amphitheatre',
    'amphitheater',
    'amfiteatri',
    'amfiteatër',
    'amfi',
  ],
  Деканат: ["dean's office", 'dekanati', 'dekanat', 'dekanlık'],
  Конференциска: [
    'conference room',
    'salla e konferencave',
    'konferans salonu',
  ],
  'Студентска Служба': [
    'student services',
    'student affairs',
    'shërbimi studentor',
    'shërbimi i studentëve',
    'öğrenci işleri',
  ],
};

// Where the answer writes the room, in Cyrillic ("Б3.2") or Latin ("B3.2").
const roomIndex = (answer: string, name: string): number => {
  const found = [
    wordIndex(answer, name),
    wordIndex(toLatin(answer), toLatin(name)),
    ...(ROOM_NAMES[name] ?? []).map((other) => wordIndex(answer, other)),
  ].filter((index) => index !== -1);

  return found.length === 0 ? -1 : Math.min(...found);
};

export const selectRooms = (
  widgets: readonly ChatWidget[],
  answer: string,
): Room[] => {
  const found = new Map<string, { index: number; item: Room }>();

  for (const widget of widgets) {
    if (widget.type !== 'rooms') {
      continue;
    }

    for (const room of widget.rooms) {
      const key = room.name.toLocaleLowerCase('mk');
      const index = roomIndex(answer, room.name);

      if (index !== -1 && !found.has(key)) {
        found.set(key, { index, item: room });
      }
    }
  }

  return byMention(found, MAX_SHOWN_ROOMS);
};

export type ShownPayment = Payment & {
  // The labels of the variants the answer talks about.
  named: readonly string[];
  // The page that fills in the order, on the variant when only one is named.
  orderUrl: string;
  payee: string;
};

// Five fees make up a semester.
const MAX_SHOWN_PAYMENTS = 6;
const PAYMENT_PAGE = /https?:\/\/payments\.finki-hub\.com\S*/gu;
const STEM_LENGTH = 5;
const MIN_NAME_WORD = 3;
// "Индекс-продолжение" is two words, "Е-УКИМ" one.
const NAME_BREAK = /\s+|(?<=\p{Letter}{3})-(?=\p{Letter}{3})/u;

const wordStartIndex = (haystack: string, stem: string): number => {
  for (
    let index = haystack.indexOf(stem);
    index !== -1;
    index = haystack.indexOf(stem, index + 1)
  ) {
    if (index === 0 || !WORD_CHAR.test(haystack.charAt(index - 1))) {
      return index;
    }
  }

  return -1;
};

// Lower case, with "двегодишни" spelled as the labels do, "двогодишни".
const nameText = (value: string): string =>
  lowerCase(value).replaceAll('двегодишн', 'двогодишн');

const nameWords = (name: string): string[] => {
  const words = nameText(name).replaceAll(':', '').split(NAME_BREAK);
  const long = words.filter((word) => word.length >= MIN_NAME_WORD);

  // One word of several, as in "Në akreditim më të ri", would say too little.
  return long.length > 1 ? long : words;
};

// Where the answer names the fee, its words inflected as they may be:
// "мирувањето на студиите" names "Мирување на студиите". Every word of three
// letters or more must start a word of the answer.
const paymentNameIndex = (answer: string, name: string): number => {
  const words = nameWords(name);
  let first = -1;

  for (const word of words) {
    const stem = word.slice(0, STEM_LENGTH);
    const index = wordStartIndex(nameText(answer), stem);

    if (index === -1) {
      return -1;
    }

    first = first === -1 ? index : Math.min(first, index);
  }

  return first;
};

// Numbers of denars, as "2.000 ден.", "**2000** денари" or "300 или 1.500
// денари", but not "100 дена".
const PRICES =
  /\d(?:[\d\s*,./–-]|или|и|до){0,40}(?:ден(?!\p{Letter})|денар|мкд)/giu;
const NUMBER = /\d+(?:\.\d{3})*(?:,\d+)?/gu;

// Whether the answer writes the amount as a price.
const writesAmount = (answer: string, amount: number | undefined): boolean =>
  amount !== undefined &&
  (answer.match(PRICES) ?? [])
    .flatMap((prices) => prices.match(NUMBER) ?? [])
    .some(
      (number) =>
        Number(number.replaceAll('.', '').replace(',', '.')) === amount,
    );

// A sentence or a line; the dots in "2.000" and "300 ден. за" end neither.
const SENTENCE =
  /(?:[^\n!.;?]|[!.;?](?!\s)|(?<=ден)\.(?!\s+\p{Uppercase_Letter}))+/gu;
// Not "оцена", "причина" or "платформа".
const MONEY =
  /(?<!\p{Letter})(?:денар|(?:на|у)?пла[тќ](?!ф)|чин[аи]|цен[аи]|такс|трошо)/iu;
const OTHER_MONEY = wordPattern([
  // English
  'cost',
  String.raw`fees?(?!\p{Letter})`,
  'paid',
  'pay',
  'price',
  // Albanian
  'çmim',
  'kushto',
  'pages[aeë]',
  'pagu',
  'taks[aë]',
  'taksit',
  // Turkish
  'fiyat',
  'harç',
  'öde(?!v)',
  'tutar(?!l)',
  'ücret',
]);
const NUMBER_CELL = /\|[\s*]*\d/u;

const isAboutMoney = (sentence: string): boolean =>
  MONEY.test(sentence) ||
  OTHER_MONEY.test(sentence) ||
  NUMBER_CELL.test(sentence) ||
  sentence.match(PRICES) !== null;

const NAME_AND = / (?:и|and|dhe|ve) /u;

// "Електронско запишување и заверување на семестар" goes by its first part too,
// where the same sentence gives its price.
const shortNameIndex = (
  sentence: string,
  name: string,
  amount: number | undefined,
): number => {
  const [short, rest] = name.split(NAME_AND, 2);

  return short !== undefined &&
    rest !== undefined &&
    writesAmount(sentence, amount)
    ? paymentNameIndex(sentence, amountText(short))
    : -1;
};

// Where the answer names the fee: all its words in one sentence, or anywhere
// when its price is there too. Words spread over an answer mean nothing alone:
// "диплома" and "други документи" are not "Документи по дипломирање". A fee of
// one word and a set price, as "Индекс", is an everyday word unless its sentence
// is about money or the next one gives its price. So is any translation of one
// word, as "Participation".
const oneNameIndex = (
  answer: string,
  name: string,
  amount: number | undefined,
  isTranslation: boolean,
): number => {
  const oneWord =
    (amount !== undefined || isTranslation) && !NAME_BREAK.test(name);
  const words = amountText(name);

  const sentences = answer.matchAll(SENTENCE).toArray();

  for (const [position, sentence] of sentences.entries()) {
    const full = paymentNameIndex(sentence[0], words);
    const index =
      full === -1 ? shortNameIndex(sentence[0], name, amount) : full;
    const next = sentences[position + 1]?.[0] ?? '';

    if (
      index !== -1 &&
      (!oneWord || isAboutMoney(sentence[0]) || writesAmount(next, amount))
    ) {
      return sentence.index + index;
    }
  }

  return !oneWord && writesAmount(answer, amount)
    ? paymentNameIndex(answer, words)
    : -1;
};

// The first of the fee's names in the answer, in any of the site's languages.
const feeIndex = (
  answer: string,
  name: string,
  amount: number | undefined,
): number => {
  const found = feeNames(name)
    .map((candidate) =>
      oneNameIndex(answer, candidate, amount, candidate !== name),
    )
    .filter((index) => index !== -1);

  return found.length === 0 ? -1 : Math.min(...found);
};

// Any mention of the fee "Мирување на студиите" also names its variant
// "Мирување".
const isInTitle = (title: string, label: string): boolean =>
  feeNames(title).some((name) =>
    feeNames(label).some((part) => paymentNameIndex(name, part) !== -1),
  );

// Studies whose participation depends on the credits: the order must not open on
// the price of the others when the answer covers these too.
const PER_CREDIT = wordPattern([
  'квот',
  'кофинанс',
  'стручни',
  // English
  'co-?financ',
  'professional stud',
  'quota',
  // Albanian
  'bashkëfinanc',
  'kuot',
  'studime(?:t|ve)? profes',
  // Turkish
  'eş finans',
  'kontenjan',
  'meslek',
  'ortak finans',
]);

// A variant labelled with its fee, as "Партиципација: Двогодишни магистерски
// студии", concerns only some students: it shows only when the answer names it,
// and without the fee. Its price then stands instead of how the others work
// theirs out.
const shownVariants = (
  { amountNote, title, variants = [] }: Payment,
  named: readonly string[],
  answer: string,
): Pick<ShownPayment, 'amountNote' | 'named' | 'variants'> => {
  const prefix = `${title}: `;
  const short = (label: string) =>
    label.startsWith(prefix) ? label.slice(prefix.length) : label;
  const kept = variants
    .filter(({ label }) => !label.startsWith(prefix) || named.includes(label))
    .map((variant) => ({ ...variant, label: short(variant.label) }));

  return {
    amountNote:
      named.some((label) => label.startsWith(prefix)) &&
      !PER_CREDIT.test(answer)
        ? undefined
        : amountNote,
    named: named.map((label) => short(label)),
    variants: kept.length > 0 ? kept : undefined,
  };
};

// "30 кредити", and every number of "30 или 36 кредити" and "21–35 ЕКТС".
const CREDITS =
  /(?<![\d.,])(?<counts>\d{1,3}(?:[\s*]*(?:[,/и–-]|или|до)[\s*]*\d{1,3})*)[\s*]*(?:ектс|ects|кредит)/giu;
const MASTERS =
  /магист|едногодишн|двогодишн|master(?!card)|yüksek lisans|one-year|two-year|njëvjeçar|dyvjeçar/u;

// What starts the name of each kind of study.
const KIND_STEMS: Readonly<Record<string, readonly string[]>> = {
  'Државна квота': ['држав', 'state quota', 'state-funded', 'shtet', 'devlet'],
  Кофинансирање: [
    'кофин',
    'cofin',
    'co-fin',
    'bashkëfin',
    'eş finans',
    'ortak finans',
  ],
  'Стручни студии за програмирање': [
    'струч',
    'professional stud',
    'studimet profes',
    'studimeve profes',
    'meslek',
  ],
};

const kindStems = (label: string): readonly string[] =>
  KIND_STEMS[label] ?? [nameText(label).slice(0, STEM_LENGTH)];

// The kind of study and credits whose participation the answer works out, as a
// variant that opens the order on both. Only when the answer covers one kind of
// study and gives one such price: a wrong fee filled in is worse than none.
const creditVariant = (
  { creditPrices = [] }: Payment,
  answer: string,
): PaymentVariant | undefined => {
  const content = nameText(answer);

  if (MASTERS.test(content)) {
    return undefined;
  }

  const [kind, ...otherKinds] = creditPrices.filter(({ label }) =>
    kindStems(label).some((stem) => wordStartIndex(content, stem) !== -1),
  );
  const credits = [
    ...new Set(
      answer
        .matchAll(CREDITS)
        .flatMap(({ groups }) => groups?.['counts']?.match(/\d+/gu) ?? [])
        .map(Number),
    ),
  ];
  // One credit only states the price per credit.
  // The products of every kind, so that a sum for another one is not taken.
  const [match, ...otherMatches] = creditPrices.flatMap(
    ({ label, price, url }) =>
      credits
        .map((count) => ({ amount: Math.ceil(count * price), count }))
        .filter(
          ({ amount, count }) => count > 1 && writesAmount(answer, amount),
        )
        .map(({ amount, count }) => ({ amount, count, label, url })),
  );

  return match !== undefined &&
    otherMatches.length === 0 &&
    otherKinds.length === 0 &&
    match.label === kind?.label
    ? {
        amount: match.amount,
        credits: match.count,
        label: match.label,
        url: `${match.url}&credits=${String(match.count)}`,
      }
    : undefined;
};

// The fees the answer names, by their title or one of their variants.
export const selectPayments = (
  widgets: readonly ChatWidget[],
  answerText: string,
): ShownPayment[] => {
  // The words of a page's address are not the answer's.
  const answer = amountText(answerText.replaceAll(PAYMENT_PAGE, ' '));
  const found = new Map<string, { index: number; item: ShownPayment }>();

  for (const widget of widgets) {
    if (widget.type !== 'payments') {
      continue;
    }

    for (const payment of widget.items) {
      const variants = payment.variants ?? [];
      // An answer may word a variant its own way and still give its price.
      const named = variants
        .filter(
          ({ amount, label }) =>
            feeIndex(answer, label, undefined) !== -1 ||
            writesAmount(answer, amount),
        )
        .map(({ label }) => label);
      const shown = shownVariants(payment, named, answer);
      // The order opens on a variant only when no other one can be meant: a
      // wrong fee filled in is worse than one left to choose.
      const only = variants.find(({ label }) => label === named[0]);
      const orderUrl =
        only !== undefined &&
        named.length === 1 &&
        feeIndex(answer, only.label, only.amount) !== -1 &&
        !isInTitle(payment.title, only.label) &&
        !(
          only.label.startsWith(`${payment.title}: `) && PER_CREDIT.test(answer)
        )
          ? only.url
          : undefined;
      const indexes = [
        { amount: payment.amount, label: payment.title },
        ...variants,
      ]
        .map(({ amount, label }) => feeIndex(answer, label, amount))
        .filter((index) => index !== -1);

      const credit = creditVariant(payment, answer);

      if (indexes.length > 0 && !found.has(payment.url)) {
        found.set(payment.url, {
          index: Math.min(...indexes),
          item: {
            ...payment,
            ...shown,
            ...(credit && {
              amountNote: undefined,
              named: [credit.label],
              variants: [credit],
            }),
            orderUrl: credit?.url ?? orderUrl ?? payment.url,
            payee: widget.payee,
          },
        });
      }
    }
  }

  return byMention(found, MAX_SHOWN_PAYMENTS);
};

const MAX_SHOWN_EXAM_SESSIONS = 4;

// The sessions whose first or last day the answer gives, in its order. A date
// of another year is another session's, so an answer about a past one gets no
// card of a coming one.
export const selectExamSessions = (
  widgets: readonly ChatWidget[],
  answer: string,
): ExamSession[] => {
  const dates = answerDates(answer);
  const found = new Map<string, { index: number; item: ExamSession }>();

  for (const widget of widgets) {
    if (widget.type !== 'examSessions') {
      continue;
    }

    for (const item of widget.items) {
      const indexes = [item.starts, item.ends].flatMap((day) =>
        dayMentions(dates, day),
      );

      if (indexes.length > 0) {
        found.set(item.session, { index: Math.min(...indexes), item });
      }
    }
  }

  return byMention(found, MAX_SHOWN_EXAM_SESSIONS);
};

const MAX_SHOWN_EXAMS = 12;

const examOrder = (exam: Exam): string => `${exam.date} ${exam.starts ?? ''}`;

// The names a text mentions, in lowercase. A longer one hides a shorter one
// inside it, so „Веројатност и статистика“ is not also „Статистика“.
const mentionedNames = (
  answer: string,
  names: readonly string[],
): Set<string> => {
  const longestFirst = [
    ...new Set(names.map((name) => name.toLocaleLowerCase('mk'))),
  ].toSorted((a, b) => b.length - a.length);
  const mentioned = new Set<string>();
  let rest = answer.toLocaleLowerCase('mk');

  for (const name of longestFirst) {
    if (wordIndex(rest, name) === -1) {
      continue;
    }

    mentioned.add(name);
    rest = rest.replaceAll(name, '|');
  }

  return mentioned;
};

// Schedules write "Калкулус/ Математика 1", so its courses' names count too.
const examNames = ({ courses = [], coursesEn = [], title }: Exam): string[] => [
  title,
  ...courses,
  ...coursesEn,
];

// The exams of a program in two groups, when it has both kinds among them.
export const examGroups = (
  exams: readonly Exam[],
): undefined | { elective: Exam[]; mandatory: Exam[] } => {
  const mandatory = exams.filter((exam) => exam.mandatory === true);
  const elective = exams.filter((exam) => exam.mandatory === false);

  return mandatory.length > 0 &&
    elective.length > 0 &&
    mandatory.length + elective.length === exams.length
    ? { elective, mandatory }
    : undefined;
};

// The exams whose day the answer gives, mandatory ones first, then soonest
// first. Many exams share a day, so one from a list of several courses must
// also be named.
export const selectExams = (
  widgets: readonly ChatWidget[],
  answer: string,
  question = '',
): Exam[] => {
  const dates = answerDates(answer);
  const found = new Map<string, Exam>();

  for (const widget of widgets) {
    if (widget.type !== 'exams') {
      continue;
    }

    const names = widget.items.flatMap(examNames);
    const inAnswer = mentionedNames(answer, names);
    const inQuestion = mentionedNames(question, names);

    for (const exam of widget.items) {
      const named =
        widget.course !== undefined ||
        examNames(exam).some((name) => {
          const key = name.toLocaleLowerCase('mk');
          return inAnswer.has(key) || inQuestion.has(key);
        });

      if (named && dayMentions(dates, exam.date).length > 0) {
        found.set(`${exam.title}|${examOrder(exam)}`, exam);
      }
    }
  }

  const exams = found
    .values()
    .toArray()
    .toSorted((a, b) => (examOrder(a) < examOrder(b) ? -1 : 1));
  const groups = examGroups(exams);

  return (
    groups === undefined ? exams : [...groups.mandatory, ...groups.elective]
  ).slice(0, MAX_SHOWN_EXAMS);
};

// "Dönem" is also an exam session, so it needs its season.
const SEMESTER_WORD = /семест|semest|yarıyıl|yariyil/iu;
const SEASON_TERM = wordPattern([
  'bahar dönem',
  'güz dönem',
  'kış dönem',
  'yaz dönem',
]);
const WINTER_WORD = /зимск|zimsk|winter/iu;
const OTHER_WINTER_WORD = wordPattern([
  'autumn semest',
  'dim[ëe]r',
  'fall semest',
  String.raw`g[üu]z(?!\p{Letter})`,
  String.raw`k[ıi][şs](?!\p{Letter})`,
]);
const SUMMER_WORD = /летн|letn|summer/iu;
const OTHER_SUMMER_WORD = wordPattern([
  String.raw`bahar(?!\p{Letter})`,
  'spring',
  'veror',
  String.raw`yaz(?!\p{Letter})`,
]);

// The semesters a question asks about by name, as in "Кога завршува зимскиот
// семестар?", where the answer may give a different milestone's date.
const askedAbout = (semester: Semester, question: string): boolean => {
  if (!SEMESTER_WORD.test(question) && !SEASON_TERM.test(question)) {
    return false;
  }

  const winter = WINTER_WORD.test(question) || OTHER_WINTER_WORD.test(question);
  const summer = SUMMER_WORD.test(question) || OTHER_SUMMER_WORD.test(question);

  return winter === summer || (semester.kind === 'WINTER' ? winter : summer);
};

// A semester card only when the answer talks about its dates or the question asks
// about it; the agent checks the calendar for many date questions that have
// nothing to do with the semester.
export const selectSemesters = (
  widgets: readonly ChatWidget[],
  answer: string,
  question = '',
): Semester[] => {
  const found = new Map<string, Semester>();
  const days = answerDays(answer);

  for (const widget of widgets) {
    if (widget.type !== 'semester') {
      continue;
    }

    for (const semester of widget.semesters) {
      const dates = [
        semester.start,
        semester.end,
        semester.enrollmentStart,
        semester.enrollmentEnd,
      ].filter((value) => value !== undefined);

      if (
        askedAbout(semester, question) ||
        dates.some((value) => mentionsDate(answer, days, value))
      ) {
        found.set(`${semester.year}-${semester.kind}`, semester);
      }
    }
  }

  return found.values().toArray();
};
