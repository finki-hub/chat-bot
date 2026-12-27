import { CalendarClock, ExternalLink } from 'lucide-react';

import type { ExamSession } from '@/lib/widgets';

import { CalendarButton, TitledCard } from '@/components/chat/info-cards';
import {
  dayNumber,
  downloadCalendar,
  examSessionsCalendar,
} from '@/lib/calendar';
import { cardGrid } from '@/lib/card-grid';
import { daysText } from '@/lib/day-text';
import { fill, type Translate } from '@/lib/i18n';
import { formatDocumentDate } from '@/lib/source-groups';
import { useT } from '@/lib/use-language';

const progressText = (
  t: Translate,
  { ends, starts }: ExamSession,
  today: string,
): string => {
  if (today > ends) {
    return t('widgets.examSession.finished');
  }

  return today < starts
    ? fill(t('widgets.semester.startsIn'), {
        days: daysText(t, dayNumber(starts) - dayNumber(today)),
      })
    : t('widgets.examSession.ongoing');
};

const ExamSessionCard = ({
  session,
  today,
}: {
  session: ExamSession;
  today: null | string;
}) => {
  const t = useT();

  return (
    <li className="flex min-w-0 flex-col gap-1 p-3">
      <span className="text-sm font-medium">{session.session}</span>
      <span className="text-base font-semibold tabular-nums">
        {formatDocumentDate(session.starts)} –{' '}
        {formatDocumentDate(session.ends)}
      </span>
      {today === null ? null : (
        <span className="text-xs text-muted-foreground">
          {progressText(t, session, today)}
        </span>
      )}
      {session.url === undefined ? (
        <span className="text-xs text-muted-foreground">
          {t('widgets.examSession.unpublished')}
        </span>
      ) : (
        <a
          className="mt-1 inline-flex w-fit items-center gap-1.5 rounded-md bg-primary px-3 py-1.5 text-sm font-medium text-primary-foreground hover:bg-primary/90 focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none pointer-coarse:min-h-11"
          href={session.url}
          rel="noopener noreferrer"
          target="_blank"
        >
          {t('widgets.examSession.schedule')}
          <ExternalLink
            aria-hidden="true"
            className="size-3.5"
          />
        </a>
      )}
    </li>
  );
};

export const ExamSessionCards = ({
  sessions,
  today,
}: {
  sessions: readonly ExamSession[];
  today: null | string;
}) => {
  const t = useT();

  const open =
    today === null ? [] : sessions.filter(({ ends }) => ends >= today);

  return (
    <TitledCard
      action={
        open.length > 0 ? (
          <CalendarButton
            onClick={() => {
              downloadCalendar(
                examSessionsCalendar(t, open),
                'ispitni-sesii-finki.ics',
              );
            }}
            title={t('widgets.examSessionsCalendarHint')}
          />
        ) : null
      }
      icon={CalendarClock}
      label={t('widgets.examSessions')}
      testId="widget-exam-sessions"
    >
      <ul className={cardGrid(sessions.length)}>
        {sessions.map((session) => (
          <ExamSessionCard
            key={session.session}
            session={session}
            today={today}
          />
        ))}
      </ul>
    </TitledCard>
  );
};
