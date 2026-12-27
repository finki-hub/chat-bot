'use client';

import {
  BriefcaseBusiness,
  CalendarDays,
  ExternalLink,
  type LucideIcon,
  MapPin,
  Megaphone,
  PartyPopper,
  UserRound,
  UsersRound,
} from 'lucide-react';
import { useId, useMemo, useState } from 'react';

import { AnswerContext } from '@/components/chat/answer-context';
import { CourseCard } from '@/components/chat/course-card';
import { ExamCards } from '@/components/chat/exam-card';
import { ExamSessionCards } from '@/components/chat/exam-session-card';
import {
  BuildingCards,
  CalendarButton,
  PersonCard,
  RoomCards,
  SemesterCard,
  TitledCard,
} from '@/components/chat/info-cards';
import { PaymentCards } from '@/components/chat/payment-card';
import { Button } from '@/components/ui/button';
import { linksIn } from '@/lib/answer-links';
import { type Building, selectBuildings } from '@/lib/buildings';
import {
  dayNumber,
  downloadCalendar,
  kindLabel,
  timetableCalendar,
  weekdayName,
} from '@/lib/calendar';
import { selectCourses } from '@/lib/course-widget';
import { type TKey } from '@/lib/i18n';
import { formatDocumentDate } from '@/lib/source-groups';
import { useLanguage, useT } from '@/lib/use-language';
import { useNow } from '@/lib/use-today';
import { cn } from '@/lib/utils';
import {
  type AnnouncementBoard,
  type BoardAnnouncement,
  type ChatWidget,
  parseWidgets,
  selectAnnouncements,
  selectExams,
  selectExamSessions,
  selectPayments,
  selectPeople,
  selectRooms,
  selectSemesters,
  type TimetableEntry,
  type TimetableWidget,
  timetableWidgets,
  WEEKDAYS,
  withCourseNames,
} from '@/lib/widgets';

const NEW_FOR_DAYS = 7;
const COLLAPSED_ENTRIES = 8;

const BOARD_ICONS: Record<AnnouncementBoard, LucideIcon> = {
  настани: PartyPopper,
  огласи: Megaphone,
  'работа и пракса': BriefcaseBusiness,
};

const BOARD_LABELS: Record<AnnouncementBoard, TKey> = {
  настани: 'widgets.board.events',
  огласи: 'widgets.board.notices',
  'работа и пракса': 'widgets.board.jobs',
};

const isNew = (
  published: string | undefined,
  today: null | string,
): boolean => {
  if (published === undefined || today === null) {
    return false;
  }

  const age = dayNumber(today) - dayNumber(published);

  return age >= 0 && age < NEW_FOR_DAYS;
};

const WHITESPACE_RUN = /\s+/gu;
const LEADING_PUNCTUATION = /^[\s.:–-]+/u;

const collapse = (value: string): string =>
  value.replaceAll(WHITESPACE_RUN, ' ').trim();

// Many announcements open with their own title, so the excerpt skips it.
const excerptAfterTitle = (item: BoardAnnouncement): string | undefined => {
  if (item.excerpt === undefined) {
    return undefined;
  }

  const excerpt = collapse(item.excerpt);
  const title = collapse(item.title);
  const rest = excerpt
    .toLocaleLowerCase('mk')
    .startsWith(title.toLocaleLowerCase('mk'))
    ? excerpt.slice(title.length).replace(LEADING_PUNCTUATION, '')
    : excerpt;

  return rest === '' ? undefined : rest;
};

const AnnouncementCard = ({
  item,
  today,
}: {
  item: BoardAnnouncement;
  today: null | string;
}) => {
  const t = useT();

  const date = formatDocumentDate(item.published);
  const excerpt = excerptAfterTitle(item);

  return (
    <li className="min-w-0">
      <a
        className="group/card flex h-full min-w-0 flex-col rounded-md p-2 transition-colors hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        href={item.url}
        rel="noopener noreferrer"
        target="_blank"
      >
        {date === null && !isNew(item.published, today) ? null : (
          <span className="flex items-center gap-2 text-xs text-muted-foreground">
            {date === null ? null : (
              <time dateTime={item.published}>{date}</time>
            )}
            {isNew(item.published, today) ? (
              <span className="rounded-full bg-primary/10 px-1.5 py-px font-medium text-primary">
                {t('widgets.new')}
              </span>
            ) : null}
          </span>
        )}
        <span className="mt-1 line-clamp-3 text-sm font-medium leading-snug text-foreground group-hover/card:underline">
          {item.title}
        </span>
        {excerpt === undefined ? null : (
          <span className="mt-1 line-clamp-2 text-xs leading-relaxed text-muted-foreground">
            {excerpt}
          </span>
        )}
        <span className="mt-auto inline-flex items-center gap-1 pt-2 text-xs font-medium text-primary">
          {t('widgets.announcement.open')}
          <ExternalLink
            aria-hidden="true"
            className="size-3"
          />
        </span>
      </a>
    </li>
  );
};

const AnnouncementCards = ({
  items,
  today,
}: {
  items: readonly BoardAnnouncement[];
  today: null | string;
}) => {
  const t = useT();

  // One board's icon and name when they all agree, the general one otherwise.
  const boards = new Set(items.map((item) => item.board));
  const board: AnnouncementBoard =
    boards.size === 1 ? (items[0]?.board ?? 'огласи') : 'огласи';

  return (
    <TitledCard
      icon={BOARD_ICONS[board]}
      label={t(BOARD_LABELS[board])}
      testId="widget-announcements"
    >
      <ul
        className={cn(
          'grid gap-1 p-1',
          items.length > 1 && 'sm:grid-cols-2',
          items.length > 2 && 'lg:grid-cols-3',
        )}
      >
        {items.map((item) => (
          <AnnouncementCard
            item={item}
            key={item.url}
            today={today}
          />
        ))}
      </ul>
    </TitledCard>
  );
};

const KIND_STYLES: Record<string, string> = {
  ав: 'bg-muted text-foreground/80',
  лв: 'bg-muted text-foreground/80',
  п: 'bg-primary/10 text-primary',
};

const byDayAndTime = (a: TimetableEntry, b: TimetableEntry): number =>
  WEEKDAYS.indexOf(a.day) - WEEKDAYS.indexOf(b.day) ||
  a.starts.localeCompare(b.starts);

const EntryDetail = ({
  icon: Icon,
  label,
  value,
}: {
  icon: LucideIcon;
  label: string;
  value: string;
}) => (
  <span className="inline-flex min-w-0 items-start gap-1">
    <Icon
      aria-hidden="true"
      className="mt-0.5 size-3 shrink-0"
    />
    <span className="sr-only">{label}: </span>
    <span className="min-w-0 break-words">{value}</span>
  </span>
);

// For what „Прикажи ги сите“ adds.
const ADDED =
  'motion-safe:animate-in motion-safe:fade-in-0 motion-safe:duration-300';

// The teachers of every class, named once above a timetable of several.
const sharedStaff = (entries: readonly TimetableEntry[]): readonly string[] =>
  entries.length < 2
    ? []
    : (entries[0]?.staff ?? []).filter((name) =>
        entries.every((entry) => entry.staff.includes(name)),
      );

const TimetableRow = ({
  added,
  entry,
  shared,
}: {
  added: boolean;
  entry: TimetableEntry;
  shared: readonly string[];
}) => {
  const t = useT();

  const kind = kindLabel(t, entry.kind);

  return (
    <li className={cn('flex gap-3 py-2 first:pt-0 last:pb-0', added && ADDED)}>
      <span className="w-[5.5rem] shrink-0 pt-px text-xs tabular-nums text-muted-foreground">
        {entry.starts}–{entry.ends}
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex flex-wrap items-center gap-x-2 gap-y-1">
          <span className="text-sm font-medium leading-snug">
            {entry.course}
          </span>
          {kind === undefined ? null : (
            <span
              className={cn(
                'rounded px-1.5 py-px text-[0.6875rem] font-medium',
                KIND_STYLES[entry.kind ?? ''] ?? 'bg-muted text-foreground/80',
              )}
            >
              {kind}
            </span>
          )}
        </span>
        <span className="mt-1 flex flex-wrap gap-x-3 gap-y-0.5 text-xs text-muted-foreground">
          {entry.room === undefined ? null : (
            <EntryDetail
              icon={MapPin}
              label={t('widgets.room')}
              value={entry.room}
            />
          )}
          {entry.staff.length === shared.length ? null : (
            <EntryDetail
              icon={UserRound}
              label={t('widgets.staff')}
              value={entry.staff.join(', ')}
            />
          )}
          {entry.groups === undefined ? null : (
            <EntryDetail
              icon={UsersRound}
              label={t('widgets.groups')}
              value={entry.groups}
            />
          )}
        </span>
      </span>
    </li>
  );
};

const TimetableCard = ({ widget: found }: { widget: TimetableWidget }) => {
  const t = useT();
  const widget = withCourseNames(useLanguage(), found);

  const [expanded, setExpanded] = useState(false);
  const listId = useId();
  const entries = widget.entries.toSorted(byDayAndTime);
  const shown = expanded ? entries : entries.slice(0, COLLAPSED_ENTRIES);
  const firstDays = new Set(
    entries.slice(0, COLLAPSED_ENTRIES).map((entry) => entry.day),
  );
  const days = WEEKDAYS.filter((day) =>
    shown.some((entry) => entry.day === day),
  );
  const start = formatDocumentDate(widget.start);
  const end = formatDocumentDate(widget.end);
  const calendar = timetableCalendar(t, widget);
  const staff = sharedStaff(entries);

  return (
    <TitledCard
      action={
        calendar === null ? null : (
          <CalendarButton
            onClick={() => {
              downloadCalendar(calendar, 'raspored-finki.ics');
            }}
            title={t('widgets.addToCalendarHint')}
          />
        )
      }
      icon={CalendarDays}
      label={t('widgets.timetable')}
      subtitle={
        <>
          {staff.length === 0 ? null : (
            <span className="block text-xs text-muted-foreground">
              <span className="sr-only">{t('widgets.staff')}: </span>
              {staff.join(', ')}
            </span>
          )}
          {start === null || end === null ? null : (
            <span className="block text-xs tabular-nums text-muted-foreground">
              {start} – {end}
            </span>
          )}
        </>
      }
      testId="widget-timetable"
    >
      <div
        className="space-y-3 px-3 py-3"
        id={listId}
      >
        {days.map((day) => (
          // A new day fades in whole, heading included.
          <div
            className={firstDays.has(day) ? undefined : ADDED}
            key={day}
          >
            <h4 className="mb-1.5 text-[0.6875rem] font-semibold uppercase tracking-wide text-muted-foreground">
              {weekdayName(t, day)}
            </h4>
            <ul className="divide-y divide-border/50">
              {shown
                .filter((entry) => entry.day === day)
                .map((entry) => (
                  <TimetableRow
                    added={
                      firstDays.has(day) &&
                      entries.indexOf(entry) >= COLLAPSED_ENTRIES
                    }
                    entry={entry}
                    key={`${entry.day}-${entry.starts}-${entry.course}-${entry.groups ?? ''}-${entry.room ?? ''}`}
                    shared={staff}
                  />
                ))}
            </ul>
          </div>
        ))}
      </div>
      {entries.length > COLLAPSED_ENTRIES ? (
        <div className="border-t border-border/60 px-3 py-1.5">
          <Button
            aria-controls={listId}
            aria-expanded={expanded}
            className="min-h-11 px-0 text-xs sm:pointer-fine:min-h-8"
            onClick={() => {
              setExpanded(!expanded);
            }}
            size="sm"
            type="button"
            variant="link"
          >
            {expanded
              ? t('widgets.showLess')
              : `${t('widgets.showAll')} (${String(entries.length)})`}
          </Button>
        </div>
      ) : null}
    </TitledCard>
  );
};

const timetableKey = (widget: TimetableWidget): string => {
  const first = widget.entries[0];

  return [
    widget.start,
    first?.day,
    first?.starts,
    first?.course,
    widget.entries.length,
  ].join('|');
};

// Cards from structured tool results, under the answer text.
export const ChatWidgets = ({
  answer,
  entering = false,
  question,
  shownCourses,
  widgets,
}: {
  answer: string;
  // The answer was just written, so its cards ease in under it.
  entering?: boolean;
  question?: string;
  // Courses whose cards already stand higher in the conversation.
  shownCourses?: ReadonlySet<string>;
  widgets: readonly ChatWidget[] | undefined;
}) => {
  // Stored and shared conversations replay saved metadata, so it is checked again.
  const checked = parseWidgets(widgets);
  const announcements = selectAnnouncements(checked, answer);
  const timetables = timetableWidgets(checked);
  const now = useNow();
  const answerFacts = useMemo(
    () => ({ answer, links: linksIn(answer) }),
    [answer],
  );
  const today = now === null ? null : now.slice(0, 10);
  // Cards that depend on the date wait for the browser's.
  const people =
    now === null || today === null
      ? []
      : selectPeople(checked, { answer, now, question, today });
  const rooms = selectRooms(checked, answer);
  const shownBuildings = selectBuildings(rooms, answer, question);
  // A building with a room card gets its map there.
  const hasRoom = ({ code }: Building): boolean =>
    rooms.some((room) => room.building === code);
  const roomBuildings = shownBuildings.filter((building) => hasRoom(building));
  const buildings = shownBuildings.filter((building) => !hasRoom(building));
  const semesters =
    today === null ? [] : selectSemesters(checked, answer, question);
  const examSessions = selectExamSessions(checked, answer);
  const exams = today === null ? [] : selectExams(checked, answer, question);
  const courses = selectCourses(checked, { answer, question });
  const payments = selectPayments(checked, answer);

  const cards = [
    courses,
    announcements,
    timetables,
    people,
    rooms,
    buildings,
    semesters,
    examSessions,
    exams,
    payments,
  ];

  if (cards.every((list) => list.length === 0)) {
    return null;
  }

  return (
    <AnswerContext value={answerFacts}>
      <div
        className={cn(
          'mt-1 flex flex-col gap-3',
          entering &&
            'motion-safe:*:animate-in motion-safe:*:fade-in-0 motion-safe:*:slide-in-from-bottom-2 motion-safe:*:duration-300',
        )}
        data-testid="chat-widgets"
      >
        {courses.map((course) => (
          <CourseCard
            alone={courses.length === 1}
            course={course}
            key={course.name}
            repeated={shownCourses?.has(course.name) ?? false}
          />
        ))}
        {people.map((person) => (
          <PersonCard
            key={person.name}
            person={person}
            today={today ?? ''}
          />
        ))}
        {payments.length > 0 ? <PaymentCards payments={payments} /> : null}
        {rooms.length > 0 ? (
          <RoomCards
            buildings={roomBuildings}
            rooms={rooms}
          />
        ) : null}
        {buildings.length > 0 ? <BuildingCards buildings={buildings} /> : null}
        {semesters.map((semester) => (
          <SemesterCard
            key={`${semester.year}-${semester.kind}`}
            semester={semester}
            today={today ?? ''}
          />
        ))}
        {exams.length > 0 ? (
          <ExamCards
            exams={exams}
            today={today ?? ''}
          />
        ) : null}
        {examSessions.length > 0 ? (
          <ExamSessionCards
            sessions={examSessions}
            today={today}
          />
        ) : null}
        {timetables.map((widget) => (
          <TimetableCard
            key={timetableKey(widget)}
            widget={widget}
          />
        ))}
        {announcements.length > 0 ? (
          <AnnouncementCards
            items={announcements}
            today={today}
          />
        ) : null}
      </div>
    </AnswerContext>
  );
};
