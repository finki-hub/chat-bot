'use client';

import { BookOpen, ChevronDown, ExternalLink } from 'lucide-react';
import { useId, useState } from 'react';

import type { Language, Translate } from '@/lib/i18n';

import { useAnswer, useInAnswer } from '@/components/chat/answer-context';
import { Reveal } from '@/components/ui/reveal';
import {
  type Course,
  type CourseChannels,
  courseListingUrl,
  type CourseRecordings,
  type CourseWeek,
} from '@/lib/course-widget';
import { useLanguage, useT } from '@/lib/use-language';
import { cn } from '@/lib/utils';

const Fact = ({ label, value }: { label: string; value: string }) => (
  <div className="min-w-0">
    <dt className="text-[0.6875rem] text-muted-foreground">{label}</dt>
    <dd className="break-words text-sm font-medium tabular-nums">{value}</dd>
  </div>
);

const semesterText = (t: Translate, semester: number): string =>
  `${String(semester)} (${
    semester % 2 === 1 ? t('widgets.course.winter') : t('widgets.course.summer')
  })`;

const Programs = ({
  label,
  mandatory,
  programs,
}: {
  label: string;
  mandatory: boolean;
  programs: readonly string[] | undefined;
}) =>
  programs === undefined ? null : (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="text-xs text-muted-foreground">{label}:</span>
      {programs.map((program) => (
        <span
          className={cn(
            'rounded px-1.5 py-px text-[0.6875rem] font-medium',
            mandatory
              ? 'bg-primary/10 text-primary'
              : 'bg-muted text-foreground/80',
          )}
          key={program}
        >
          {program}
        </span>
      ))}
    </div>
  );

const People = ({
  label,
  names,
}: {
  label: string;
  names: readonly string[] | undefined;
}) =>
  names === undefined ? null : (
    <p className="text-xs">
      <span className="text-muted-foreground">{label}: </span>
      {names.join(', ')}
    </p>
  );

const ChannelLink = ({ href, label }: { href: string; label: string }) =>
  useInAnswer()(href) ? null : (
    <a
      className="inline-flex min-h-11 items-center gap-1 rounded-sm text-xs font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:pointer-fine:min-h-0"
      href={href}
      rel="noopener noreferrer"
      target="_blank"
    >
      {label}
      <ExternalLink
        aria-hidden="true"
        className="size-3"
      />
    </a>
  );

// The course's channels; the role is named because only students with it see
// them.
const Discord = ({ channels }: { channels: readonly CourseChannels[] }) => {
  const t = useT();

  return (
    <div className="space-y-1 border-t border-border/60 px-3 py-2.5">
      {channels.map((channel) => (
        <div
          className="flex flex-wrap items-center gap-x-3 gap-y-0.5"
          key={channel.role}
        >
          <span className="text-xs text-muted-foreground">
            {t('widgets.course.discord')}:
          </span>
          {channel.chat === undefined ? null : (
            <ChannelLink
              href={channel.chat}
              label={t('widgets.course.chat')}
            />
          )}
          {channel.materials === undefined ? null : (
            <ChannelLink
              href={channel.materials}
              label={t('widgets.course.materials')}
            />
          )}
          <span className="text-xs text-muted-foreground">
            {t('widgets.course.role')}{' '}
            <span className="font-medium text-foreground">{channel.role}</span>{' '}
            {t('widgets.course.roleWhere')}
          </span>
        </div>
      ))}
    </div>
  );
};

// The course's unofficial lecture and exercise recordings, gathered by students.
const Recordings = ({ recordings }: { recordings: CourseRecordings }) => {
  const t = useT();

  return useInAnswer()(recordings.url) ? null : (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5 border-t border-border/60 px-3 py-2.5">
      <span className="text-xs text-muted-foreground">
        {t('widgets.course.recordings')}:
      </span>
      <ChannelLink
        href={recordings.url}
        label={
          recordings.count === undefined
            ? t('widgets.course.recordingsPage')
            : `${recordings.count} ${t('widgets.course.recordingsCount')}`
        }
      />
    </div>
  );
};

const Topics = ({ weeks }: { weeks: readonly CourseWeek[] }) => {
  const t = useT();

  const [expanded, setExpanded] = useState(false);
  const listId = useId();

  return (
    <div className="border-t border-border/60 px-3 py-1.5">
      <button
        aria-controls={listId}
        aria-expanded={expanded}
        className="min-h-11 rounded-sm text-xs font-medium text-primary hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:pointer-fine:min-h-8"
        onClick={() => {
          setExpanded(!expanded);
        }}
        type="button"
      >
        {expanded
          ? t('widgets.course.hideTopics')
          : `${t('widgets.course.topics')} (${String(weeks.length)})`}
      </button>
      {expanded ? (
        <Reveal>
          <ol
            className="divide-y divide-border/50 pb-1.5"
            id={listId}
          >
            {weeks.map((week) => (
              <li
                className="flex gap-3 py-1.5"
                key={week.week}
              >
                <span className="w-6 shrink-0 text-xs tabular-nums text-muted-foreground">
                  {week.week}.
                </span>
                <span className="min-w-0 text-xs">
                  {week.lecture === undefined ? null : (
                    <span className="block">{week.lecture}</span>
                  )}
                  {week.exercise === undefined ? null : (
                    <span className="block text-muted-foreground">
                      {t('widgets.course.exercises')}: {week.exercise}
                    </span>
                  )}
                </span>
              </li>
            ))}
          </ol>
        </Reveal>
      ) : null}
    </div>
  );
};

const CREDITS_RE =
  /(?<![\d,.])(?<count>\d+)[\s-]*(?:ЕКТС|ects|akts|кредит|credit|kredi)/giu;
const SEMESTER_RES = [
  // Not "2 semesters", which is how long something lasts.
  /(?<![\d,.])(?<number>\d+)(?:\.|nd|rd|st|th)?\s*(?:семестар|semest(?!ers|r[ae]))/giu,
  /(?<![\d,.])(?<number>\d+)\.\s*yarıyıl/giu,
  /(?:семестар|semest(?:[eë]r|rin?)|yarıyıl)\s*(?<number>\d+)(?!\d|[,.]\d)/giu,
];

// The answer already gives the credits ("6 кредити", "6 ЕКТС") or the
// semester ("4. семестар", "семестар 4"), so the card leaves them out.
const statesCredits = (answer: string, credits: number) =>
  answer
    .matchAll(CREDITS_RE)
    .some((match) => match.groups?.['count'] === String(credits));

const statesSemester = (answer: string, semester: number) =>
  SEMESTER_RES.some((pattern) =>
    answer
      .matchAll(pattern)
      .some((match) => match.groups?.['number'] === String(semester)),
  );

// With several courses the answer's numbers may be about another one, so only
// a lone card leaves out what the answer states.
const courseFacts = (
  t: Translate,
  course: Course,
  answer: string,
  alone: boolean,
) =>
  [
    course.code === undefined
      ? null
      : { label: t('widgets.course.code'), value: course.code },
    course.semester === undefined ||
    (alone && statesSemester(answer, course.semester))
      ? null
      : {
          label: t('widgets.course.semester'),
          value: semesterText(t, course.semester),
        },
    course.credits === undefined ||
    (alone && statesCredits(answer, course.credits))
      ? null
      : {
          label: t('widgets.course.credits'),
          value: `${String(course.credits)} ${t('widgets.course.ects')}`,
        },
    course.accreditation === undefined
      ? null
      : {
          label: t('widgets.course.accreditation'),
          value: course.accreditation,
        },
  ].filter((fact) => fact !== null);

const Facts = ({ facts }: { facts: ReturnType<typeof courseFacts> }) =>
  facts.length === 0 ? null : (
    <dl className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-border/60 px-3 py-2.5 sm:grid-cols-4">
      {facts.map((fact) => (
        <Fact
          key={fact.label}
          label={fact.label}
          value={fact.value}
        />
      ))}
    </dl>
  );

const Details = ({ course }: { course: Course }) => {
  const t = useT();

  return (
    <div className="space-y-1.5 border-t border-border/60 px-3 py-2.5">
      {course.prerequisites === undefined ? null : (
        <p className="text-xs">
          <span className="text-muted-foreground">
            {t('widgets.course.prerequisites')}:{' '}
          </span>
          {course.prerequisites}
        </p>
      )}
      <Programs
        label={t('widgets.course.mandatory')}
        mandatory
        programs={course.mandatory}
      />
      <Programs
        label={t('widgets.course.elective')}
        mandatory={false}
        programs={course.elective}
      />
      <People
        label={t('widgets.course.professors')}
        names={course.professors}
      />
      <People
        label={t('widgets.course.assistants')}
        names={course.assistants}
      />
    </div>
  );
};

const hasDetails = (course: Course): boolean =>
  course.prerequisites !== undefined ||
  course.mandatory !== undefined ||
  course.elective !== undefined ||
  course.professors !== undefined ||
  course.assistants !== undefined;

const MoreButton = ({
  controls,
  course,
  expanded,
  onToggle,
}: {
  controls: string;
  course: string;
  expanded: boolean;
  onToggle: () => void;
}) => {
  const t = useT();

  const label = expanded ? t('widgets.less') : t('widgets.more');

  return (
    <button
      aria-controls={expanded ? controls : undefined}
      aria-expanded={expanded}
      aria-label={`${label}: ${course}`}
      className="inline-flex min-h-11 items-center gap-1 rounded-sm text-xs font-medium text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring sm:pointer-fine:min-h-0"
      onClick={onToggle}
      type="button"
    >
      {label}
      <ChevronDown
        aria-hidden="true"
        className={cn(
          'size-3.5 transition-transform',
          expanded && 'rotate-180',
        )}
      />
    </button>
  );
};

// The name for the page's language, and the other one. Course names have no
// Albanian or Turkish form, so those get the English one.
const shownNames = (
  { name, nameEn }: Course,
  language: Language,
): [string, string | undefined] =>
  language === 'mk' || nameEn === undefined ? [name, nameEn] : [nameEn, name];

const OtherName = ({ course }: { readonly course: Course }) => {
  const [, otherName] = shownNames(course, useLanguage());

  return otherName === undefined ? null : (
    <span
      className="block text-xs text-muted-foreground"
      lang={otherName === course.name ? 'mk' : 'en'}
    >
      {otherName}
    </span>
  );
};

// Shows the main facts and opens to the rest. A course whose card already
// stands higher in the conversation starts without the facts; what was looked
// up for this answer (channels, recordings, topics) stays.
export const CourseCard = ({
  alone = false,
  course,
  repeated = false,
}: {
  alone?: boolean;
  course: Course;
  repeated?: boolean;
}) => {
  const t = useT();
  const [name] = shownNames(course, useLanguage());

  const [expanded, setExpanded] = useState(false);
  const moreId = useId();
  const { answer } = useAnswer();
  const facts = courseFacts(t, course, answer, alone && !repeated);
  const details = hasDetails(course);
  const foldable = details || (repeated && facts.length > 0);

  return (
    <section
      aria-label={name}
      className="rounded-lg border border-border/70 bg-muted/20"
      data-testid="widget-course"
    >
      <header className="flex flex-wrap items-start gap-2 px-3 py-2.5">
        <BookOpen
          aria-hidden="true"
          className="mt-0.5 size-4 shrink-0 text-muted-foreground"
        />
        <span className="min-w-0 flex-1 basis-32">
          <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span
              className="text-sm font-medium leading-snug"
              lang={name === course.name ? 'mk' : 'en'}
            >
              {name}
            </span>
            {course.abbreviation === undefined ? null : (
              <span className="rounded bg-muted px-1.5 py-px text-[0.6875rem] font-medium text-foreground/80">
                {course.abbreviation}
              </span>
            )}
          </span>
          {repeated ? null : <OtherName course={course} />}
        </span>
        <span className="ml-auto flex shrink-0 items-center gap-x-3">
          {foldable ? (
            <MoreButton
              controls={moreId}
              course={name}
              expanded={expanded}
              onToggle={() => {
                setExpanded(!expanded);
              }}
            />
          ) : null}
          <ChannelLink
            href={courseListingUrl(course)}
            label={t('widgets.course.details')}
          />
        </span>
      </header>
      {repeated ? null : <Facts facts={facts} />}
      {expanded ? (
        <Reveal>
          <div id={moreId}>
            {repeated ? <Facts facts={facts} /> : null}
            {details ? <Details course={course} /> : null}
          </div>
        </Reveal>
      ) : null}
      {course.discord === undefined ? null : (
        <Discord channels={course.discord} />
      )}
      {course.recordings === undefined ? null : (
        <Recordings recordings={course.recordings} />
      )}
      {course.topics === undefined ? null : <Topics weeks={course.topics} />}
    </section>
  );
};
