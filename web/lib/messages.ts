import type { Translate } from '@/lib/i18n';

const TITLE_MAX = 60;

export const deriveTitle = (t: Translate, firstUserText: string): string => {
  const newlineIndex = firstUserText.indexOf('\n');
  const firstLine = (
    newlineIndex === -1 ? firstUserText : firstUserText.slice(0, newlineIndex)
  ).trim();

  if (firstLine.length === 0) {
    return t('sidebar.new');
  }

  return firstLine.length <= TITLE_MAX
    ? firstLine
    : `${firstLine.slice(0, TITLE_MAX - 1)}…`;
};
