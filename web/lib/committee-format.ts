import { type Translate } from '@/lib/i18n';

export const formatDefenseCount = (t: Translate, count: number): string =>
  `${count} ${t(count === 1 ? 'committee.why.defenseOne' : 'committee.why.defenseMany')}`;

export const formatPaperCount = (t: Translate, count: number): string =>
  `${count} ${t(count === 1 ? 'committee.why.paperOne' : 'committee.why.paperMany')}`;
