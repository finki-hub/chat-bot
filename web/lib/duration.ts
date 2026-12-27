import type { Translate } from '@/lib/i18n';

export const formatDuration = (t: Translate, ms: number): string =>
  ms >= 1_000
    ? `${(ms / 1_000).toFixed(1).split('.').join(t('number.decimal'))}\u{A0}${t('elapsed.seconds')}`
    : `${Math.round(ms)}\u{A0}${t('elapsed.milliseconds')}`;
