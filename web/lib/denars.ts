import { t } from '@/lib/i18n';

// Browsers often lack Macedonian number formats, so "2.000,50" is built here.
export const denars = (amount: number): string => {
  const [whole = '', fraction = '00'] = amount.toFixed(2).split('.', 2);
  const groups: string[] = [];

  for (let end = whole.length; end > 0; end -= 3) {
    groups.unshift(whole.slice(Math.max(0, end - 3), end));
  }

  const decimals = fraction === '00' ? '' : `,${fraction}`;

  return `${groups.join('.')}${decimals} ${t('widgets.payment.denars')}`;
};
