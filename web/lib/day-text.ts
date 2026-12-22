import { t } from '@/lib/i18n';

// "1 ден", "21 ден", but "11 дена".
export const daysText = (days: number): string =>
  `${String(days)} ${t(days % 10 === 1 && days % 100 !== 11 ? 'widgets.examSession.day' : 'widgets.semester.days')}`;

// "Денес", "Утре", or nothing for later days.
export const relativeDay = (daysAway: number): string | undefined => {
  if (daysAway === 0) {
    return t('widgets.today');
  }

  return daysAway === 1 ? t('widgets.tomorrow') : undefined;
};
