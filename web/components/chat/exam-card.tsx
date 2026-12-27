import { CalendarCheck, MapPin } from 'lucide-react';

import { useAnswer } from '@/components/chat/answer-context';
import {
  CalendarButton,
  ExternalLinkText,
  TitledCard,
} from '@/components/chat/info-cards';
import { buildingByCode, googleMapsUrl } from '@/lib/buildings';
import {
  dayNumber,
  downloadCalendar,
  examsCalendar,
  shortDate,
} from '@/lib/calendar';
import { daysText, relativeDay } from '@/lib/day-text';
import { fill, type Translate } from '@/lib/i18n';
import { useLanguage, useT } from '@/lib/use-language';
import { type Exam, examTitle } from '@/lib/widgets';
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

const ExamRow = ({ exam, today }: { exam: Exam; today: string }) => {
  const t = useT();
  const title = examTitle(useLanguage(), exam);

  return (
    <li className="px-3 py-2.5">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <span className="text-sm font-medium">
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
        <span className="rounded-full bg-primary/10 px-1.5 py-px text-[0.6875rem] font-medium text-primary">
          {countdown(t, exam.date, today)}
        </span>
      </div>
      <p className="text-sm tabular-nums">
        <time dateTime={exam.date}>{shortDate(t, exam.date)}</time>
        {exam.starts === undefined ? null : (
          <span className="ml-2 text-muted-foreground">
            {exam.ends === undefined
              ? exam.starts
              : `${exam.starts}–${exam.ends}`}
          </span>
        )}
      </p>
      <p className="text-xs text-muted-foreground">{exam.session}</p>
      <ExamPlace exam={exam} />
    </li>
  );
};

export const ExamCards = ({
  exams,
  today,
}: {
  exams: readonly Exam[];
  today: string;
}) => {
  const t = useT();
  const language = useLanguage();

  const coming = exams.filter(({ date }) => date >= today);

  return (
    <TitledCard
      action={
        coming.length > 0 ? (
          <CalendarButton
            onClick={() => {
              downloadCalendar(
                examsCalendar(
                  t,
                  coming.map((exam) => ({
                    ...exam,
                    title: examTitle(language, exam),
                  })),
                ),
                'ispiti-finki.ics',
              );
            }}
            title={t('widgets.examsCalendarHint')}
          />
        ) : null
      }
      icon={CalendarCheck}
      label={t('widgets.exams')}
      testId="widget-exams"
    >
      <ul className="divide-y divide-border/60">
        {exams.map((exam) => (
          <ExamRow
            exam={exam}
            key={`${exam.title}-${exam.date}-${exam.starts ?? ''}`}
            today={today}
          />
        ))}
      </ul>
    </TitledCard>
  );
};
