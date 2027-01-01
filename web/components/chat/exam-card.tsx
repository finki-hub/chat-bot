import { CalendarCheck, MapPin } from 'lucide-react';
import { useId, useState } from 'react';

import { useAnswer } from '@/components/chat/answer-context';
import {
  CalendarButton,
  ExternalLinkText,
  TitledCard,
} from '@/components/chat/info-cards';
import { Button } from '@/components/ui/button';
import { buildingByCode, googleMapsUrl } from '@/lib/buildings';
import {
  dayNumber,
  downloadCalendar,
  examsCalendar,
  shortDate,
} from '@/lib/calendar';
import { daysText, relativeDay } from '@/lib/day-text';
import { fill, type Translate } from '@/lib/i18n';
import { useT } from '@/lib/use-language';
import { type Exam, examGroups, examTitle } from '@/lib/widgets';
import { wordIndex } from '@/lib/word-match';

const LAB_PREFIX = /^лаб\.\s*/u;

const countdown = (t: Translate, date: string, today: string): string => {
  const days = dayNumber(date) - dayNumber(today);

  return days < 0
    ? t('widgets.exam.passed')
    : (relativeDay(t, days) ??
        fill(t('widgets.exam.in'), { days: daysText(t, days) }));
};

// Whether the answer already lists every room.
const listsRooms = (answer: string, rooms: string): boolean =>
  rooms
    .split(',')
    .map((room) => room.trim().replace(LAB_PREFIX, ''))
    .filter((room) => room !== '')
    .every((room) => wordIndex(answer, room) !== -1);

const ExamPlace = ({ exam }: { exam: Exam }) => {
  const { answer } = useAnswer();
  const rooms =
    exam.rooms === undefined || listsRooms(answer, exam.rooms)
      ? undefined
      : exam.rooms;
  const buildings = (exam.buildings ?? []).map((code) => ({
    building: buildingByCode(code),
    code,
  }));

  return rooms === undefined && buildings.length === 0 ? null : (
    <div className="mt-1 flex items-baseline gap-1.5 text-xs text-muted-foreground">
      <MapPin
        aria-hidden="true"
        className="size-3 shrink-0 translate-y-0.5"
      />
      <span className="flex min-w-0 flex-wrap items-baseline gap-x-3 gap-y-1">
        {rooms === undefined ? null : <span>{rooms}</span>}
        {buildings.map(({ building, code }) =>
          building === undefined ? (
            <span key={code}>{code}</span>
          ) : (
            <ExternalLinkText
              href={googleMapsUrl(building)}
              key={code}
              label={code}
            />
          ),
        )}
      </span>
    </div>
  );
};

const ExamRow = ({
  exam,
  onToggle,
  selected,
  showSession,
  today,
}: {
  exam: Exam;
  // Given while the student chooses what to add to the calendar.
  onToggle?: () => void;
  selected: boolean;
  showSession: boolean;
  today: string;
}) => {
  const t = useT();
  const nameId = useId();
  const title = examTitle(t, exam);
  const name = (
    <span
      className="text-sm font-medium"
      id={nameId}
    >
      {title}
      {title === exam.title ? null : (
        <span
          className="block text-xs font-normal text-muted-foreground"
          lang="mk"
        >
          {exam.title}
        </span>
      )}
    </span>
  );

  return (
    <li className="px-3 py-2.5">
      {onToggle === undefined ? (
        name
      ) : (
        <label className="-mt-1.5 flex min-h-11 min-w-0 cursor-pointer items-center gap-2.5 sm:pointer-fine:min-h-8">
          <input
            aria-labelledby={nameId}
            checked={selected}
            className="size-5 shrink-0 accent-primary sm:pointer-fine:size-4"
            onChange={onToggle}
            type="checkbox"
          />
          {name}
        </label>
      )}
      <p className="flex items-baseline justify-between gap-3 text-sm tabular-nums">
        <span>
          <time dateTime={exam.date}>{shortDate(t, exam.date)}</time>
          {exam.starts === undefined ? null : (
            <span className="ml-2 text-muted-foreground">
              {exam.ends === undefined
                ? exam.starts
                : `${exam.starts}–${exam.ends}`}
            </span>
          )}
        </span>
        <span className="shrink-0 rounded-full bg-primary/10 px-1.5 py-px text-[0.6875rem] font-medium text-primary">
          {countdown(t, exam.date, today)}
        </span>
      </p>
      {showSession ? (
        <p className="text-xs text-muted-foreground">{exam.session}</p>
      ) : null}
      <ExamPlace exam={exam} />
    </li>
  );
};

const examKey = (exam: Exam): string =>
  `${exam.title}-${exam.date}-${exam.starts ?? ''}`;

// A longer list is folded to its first exams.
const MAX_UNFOLDED = 5;
const FOLDED = 4;

export const ExamCards = ({
  exams,
  today,
}: {
  exams: readonly Exam[];
  today: string;
}) => {
  const t = useT();
  const listId = useId();
  const [expanded, setExpanded] = useState(false);
  // The exams chosen for the calendar, while the student is choosing.
  const [chosen, setChosen] = useState<ReadonlySet<string>>();

  const coming = exams.filter(({ date }) => date >= today);
  const groups = examGroups(exams);
  const session = exams.every((exam) => exam.session === exams[0]?.session)
    ? exams[0]?.session
    : undefined;
  const folds = exams.length > MAX_UNFOLDED && chosen === undefined;
  const shown = new Set(folds && !expanded ? exams.slice(0, FOLDED) : exams);
  const selection = coming.filter((exam) => chosen?.has(examKey(exam)));

  const save = (selected: readonly Exam[]) => {
    downloadCalendar(examsCalendar(t, selected), 'ispiti-finki.ics');
  };

  const choose = () => {
    // Every student has the mandatory ones; the electives are theirs to add.
    const suggested =
      groups === undefined
        ? coming
        : coming.filter((exam) => exam.mandatory === true);
    setChosen(new Set(suggested.map(examKey)));
  };

  const toggle = (key: string) => {
    setChosen((current) => {
      const next = new Set(current);

      if (!next.delete(key)) {
        next.add(key);
      }

      return next;
    });
  };

  const several = new Set(coming.map(({ title }) => title)).size > 1;

  const calendar =
    chosen === undefined ? (
      <CalendarButton
        onClick={() => {
          if (several) {
            choose();
          } else {
            save(coming);
          }
        }}
        title={t(
          several ? 'widgets.examsCalendarChoose' : 'widgets.examsCalendarHint',
        )}
      />
    ) : (
      <div className="flex flex-wrap gap-2">
        <CalendarButton
          count={selection.length}
          onClick={() => {
            save(selection);
            setChosen(undefined);
          }}
          title={t('widgets.examsCalendarHint')}
        />
        <Button
          className="min-h-11 sm:pointer-fine:min-h-8"
          onClick={() => {
            setChosen(undefined);
          }}
          size="sm"
          type="button"
          variant="ghost"
        >
          {t('common.cancel')}
        </Button>
      </div>
    );

  const list = (listed: readonly Exam[]) => (
    <ul className="divide-y divide-border/60">
      {listed
        .filter((exam) => shown.has(exam))
        .map((exam) => {
          const key = examKey(exam);

          return (
            <ExamRow
              exam={exam}
              key={key}
              selected={chosen?.has(key) ?? false}
              showSession={session === undefined}
              today={today}
              {...(chosen !== undefined &&
                exam.date >= today && {
                  onToggle: () => {
                    toggle(key);
                  },
                })}
            />
          );
        })}
    </ul>
  );

  return (
    <TitledCard
      action={coming.length > 0 ? calendar : null}
      icon={CalendarCheck}
      label={t('widgets.exams')}
      subtitle={
        session === undefined ? null : (
          <p className="text-xs text-muted-foreground">{session}</p>
        )
      }
      testId="widget-exams"
    >
      <div id={listId}>
        {groups === undefined
          ? list(exams)
          : (['mandatory', 'elective'] as const)
              .filter((kind) => groups[kind].some((exam) => shown.has(exam)))
              .map((kind) => (
                <div
                  className="not-first:border-t not-first:border-border/60"
                  key={kind}
                >
                  <h4 className="px-3 pt-2.5 text-xs font-medium tracking-normal text-muted-foreground">
                    {t(`widgets.exam.${kind}`)}
                  </h4>
                  {list(groups[kind])}
                </div>
              ))}
      </div>
      {folds ? (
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
              : `${t('widgets.showAll')} (${String(exams.length)})`}
          </Button>
        </div>
      ) : null}
    </TitledCard>
  );
};
