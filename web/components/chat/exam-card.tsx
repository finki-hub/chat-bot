import { CalendarCheck, MapPin } from 'lucide-react';

import type { Exam } from '@/lib/widgets';

import { useAnswer } from '@/components/chat/answer-context';
import {
  CalendarButton,
  ExternalLinkText,
  SectionTitle,
} from '@/components/chat/info-cards';
import { buildingByCode, googleMapsUrl } from '@/lib/buildings';
import {
  dayNumber,
  downloadCalendar,
  examsCalendar,
  shortDate,
} from '@/lib/calendar';
import { daysText, relativeDay } from '@/lib/day-text';
import { t } from '@/lib/i18n';
import { wordIndex } from '@/lib/word-match';

const LAB_PREFIX = /^лаб\.\s*/u;

const countdown = (date: string, today: string): string => {
  const days = dayNumber(date) - dayNumber(today);

  return days < 0
    ? t('widgets.exam.passed')
    : (relativeDay(days) ?? `${t('widgets.exam.in')} ${daysText(days)}`);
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
    <div className="mt-1 flex gap-1.5 text-xs text-muted-foreground">
      <MapPin
        aria-hidden="true"
        className="mt-0.5 size-3 shrink-0"
      />
      <span className="flex min-w-0 flex-wrap gap-x-3 gap-y-1">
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

const ExamRow = ({ exam, today }: { exam: Exam; today: string }) => (
  <li className="px-3 py-2.5">
    <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
      <span className="text-sm font-medium">{exam.title}</span>
      <span className="rounded-full bg-primary/10 px-1.5 py-px text-[11px] font-medium text-primary">
        {countdown(exam.date, today)}
      </span>
    </div>
    <p className="text-sm tabular-nums">
      <time dateTime={exam.date}>{shortDate(exam.date)}</time>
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

export const ExamCards = ({
  exams,
  today,
}: {
  exams: readonly Exam[];
  today: string;
}) => {
  const coming = exams.filter(({ date }) => date >= today);

  return (
    <section
      aria-label={t('widgets.exams')}
      data-testid="widget-exams"
    >
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 [&>h3]:mb-0">
        <SectionTitle
          icon={CalendarCheck}
          label={t('widgets.exams')}
        />
        {coming.length > 0 ? (
          <CalendarButton
            onClick={() => {
              downloadCalendar(examsCalendar(coming), 'ispiti-finki.ics');
            }}
            title={t('widgets.examsCalendarHint')}
          />
        ) : null}
      </div>
      <ul className="divide-y divide-border/60 rounded-lg border border-border/70 bg-muted/20">
        {exams.map((exam) => (
          <ExamRow
            exam={exam}
            key={`${exam.title}-${exam.date}-${exam.starts ?? ''}`}
            today={today}
          />
        ))}
      </ul>
    </section>
  );
};
