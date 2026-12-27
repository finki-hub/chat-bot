import { isSingular, type Translate } from '@/lib/i18n';

// "1 ден", "21 ден", but "11 дена".
export const daysText = (t: Translate, days: number): string =>
  `${String(days)} ${t(isSingular(t, days) ? 'widgets.examSession.day' : 'widgets.semester.days')}`;

// "Денес", "Утре", or nothing for later days.
export const relativeDay = (
  t: Translate,
  daysAway: number,
): string | undefined => {
  if (daysAway === 0) {
    return t('widgets.today');
  }

  return daysAway === 1 ? t('widgets.tomorrow') : undefined;
};
