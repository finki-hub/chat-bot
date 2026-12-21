'use client';

import { BookOpen, ExternalLink } from 'lucide-react';
import { useId, useState } from 'react';

import {
  type Course,
  type CourseChannels,
  courseListingUrl,
  type CourseRecordings,
  type CourseWeek,
} from '@/lib/course-widget';
import { t } from '@/lib/i18n';
import { cn } from '@/lib/utils';

const Fact = ({ label, value }: { label: string; value: string }) => (
  <div className="min-w-0">
    <dt className="text-[11px] text-muted-foreground">{label}</dt>
    <dd className="truncate text-sm font-medium tabular-nums">{value}</dd>
  </div>
);

const semesterText = (semester: number): string =>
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
            'rounded px-1.5 py-px text-[11px] font-medium',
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

const ChannelLink = ({ href, label }: { href: string; label: string }) => (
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
const Discord = ({ channels }: { channels: readonly CourseChannels[] }) => (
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

// The course's unofficial lecture and exercise recordings, gathered by students.
const Recordings = ({ recordings }: { recordings: CourseRecordings }) => (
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

const Topics = ({ weeks }: { weeks: readonly CourseWeek[] }) => {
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
      ) : null}
    </div>
  );
};

export const CourseCard = ({ course }: { course: Course }) => {
  const facts = [
    course.code === undefined
      ? null
      : { label: t('widgets.course.code'), value: course.code },
    course.semester === undefined
      ? null
      : {
          label: t('widgets.course.semester'),
          value: semesterText(course.semester),
        },
    course.credits === undefined
      ? null
      : {
          label: t('widgets.course.credits'),
          value: `${String(course.credits)} ЕКТС`,
        },
    course.accreditation === undefined
      ? null
      : {
          label: t('widgets.course.accreditation'),
          value: course.accreditation,
        },
  ].filter((fact) => fact !== null);
  const hasDetails =
    course.prerequisites !== undefined ||
    course.mandatory !== undefined ||
    course.elective !== undefined ||
    course.professors !== undefined ||
    course.assistants !== undefined;

  return (
    <section
      aria-label={course.name}
      className="rounded-lg border border-border/70 bg-muted/20"
      data-testid="widget-course"
    >
      <header className="flex items-start gap-2 px-3 py-2.5">
        <BookOpen
          aria-hidden="true"
          className="mt-0.5 size-4 shrink-0 text-muted-foreground"
        />
        <span className="min-w-0">
          <span className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
            <span className="text-sm font-medium leading-snug">
              {course.name}
            </span>
            {course.abbreviation === undefined ? null : (
              <span className="rounded bg-muted px-1.5 py-px text-[11px] font-medium text-foreground/80">
                {course.abbreviation}
              </span>
            )}
          </span>
          {course.nameEn === undefined ? null : (
            <span
              className="block text-xs text-muted-foreground"
              lang="en"
            >
              {course.nameEn}
            </span>
          )}
        </span>
        <span className="ml-auto shrink-0">
          <ChannelLink
            href={courseListingUrl(course)}
            label={t('widgets.course.details')}
          />
        </span>
      </header>
      {facts.length > 0 ? (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-2 border-t border-border/60 px-3 py-2.5 sm:grid-cols-4">
          {facts.map((fact) => (
            <Fact
              key={fact.label}
              label={fact.label}
              value={fact.value}
            />
          ))}
        </dl>
      ) : null}
      {hasDetails ? (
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
