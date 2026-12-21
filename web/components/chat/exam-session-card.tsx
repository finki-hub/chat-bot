import { CalendarClock, ExternalLink } from 'lucide-react';

import type { ExamSession } from '@/lib/widgets';

import { SectionTitle } from '@/components/chat/info-cards';
import { dayNumber } from '@/lib/calendar';
import { t } from '@/lib/i18n';
import { formatDocumentDate } from '@/lib/source-groups';

// "1 ден", "21 ден", but "11 дена".
const daysText = (days: number): string =>
  `${String(days)} ${t(days % 10 === 1 && days % 100 !== 11 ? 'widgets.examSession.day' : 'widgets.semester.days')}`;

const progressText = ({ ends, starts }: ExamSession, today: string): string => {
  if (today > ends) {
    return t('widgets.examSession.finished');
  }

  return today < starts
    ? `${t('widgets.semester.startsIn')} ${daysText(dayNumber(starts) - dayNumber(today))}`
    : t('widgets.examSession.ongoing');
};

const ExamSessionCard = ({
  session,
  today,
}: {
  session: ExamSession;
  today: null | string;
}) => (
  <li className="flex min-w-0 flex-col gap-1 rounded-lg border border-border/70 bg-muted/20 p-3">
    <span className="text-sm font-medium">{session.session}</span>
    <span className="text-base font-semibold tabular-nums">
      {formatDocumentDate(session.starts)} – {formatDocumentDate(session.ends)}
    </span>
    {today === null ? null : (
      <span className="text-xs text-muted-foreground">
        {progressText(session, today)}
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

export const ExamSessionCards = ({
  sessions,
  today,
}: {
  sessions: readonly ExamSession[];
  today: null | string;
}) => (
  <section
    aria-label={t('widgets.examSessions')}
    data-testid="widget-exam-sessions"
  >
    <SectionTitle
      icon={CalendarClock}
      label={t('widgets.examSessions')}
    />
    <ul className={`grid gap-2 ${sessions.length > 1 ? 'sm:grid-cols-2' : ''}`}>
      {sessions.map((session) => (
        <ExamSessionCard
          key={session.session}
          session={session}
          today={today}
        />
      ))}
    </ul>
  </section>
);
