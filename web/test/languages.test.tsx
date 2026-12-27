import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { cookies } from 'next/headers';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { LanguageMenu } from '@/components/shell/language-menu';
import { LanguageProvider } from '@/components/shell/language-provider';
import { shortDate, weekdayName } from '@/lib/calendar';
import { daysText } from '@/lib/day-text';
import { denars } from '@/lib/denars';
import { formatQuotaLeft, LANGUAGES, type TKey, translators } from '@/lib/i18n';
import { mk } from '@/lib/locales/mk';
import { getChosenLanguage, getLanguage } from '@/lib/server-language';
import { useT } from '@/lib/use-language';

vi.mock('next/headers', () => ({
  cookies: vi.fn<() => Promise<Map<string, unknown>>>(),
}));

const KEYS = Object.keys(mk) as TKey[];
const placeholders = (text: string) => new Set(text.match(/\{\w+\}/gu));

const Greeting = () => {
  const t = useT();

  return <p>{t('thread.emptyTitle')}</p>;
};

const chooseCookie = (value?: string) => {
  vi.mocked(cookies).mockResolvedValue(
    new Map(
      value === undefined ? [] : [['finki-hub-lang', { value }]],
    ) as unknown as Awaited<ReturnType<typeof cookies>>,
  );
};

describe('translations', () => {
  it.each(LANGUAGES)('fill the same placeholders in %s', (language) => {
    const t = translators[language];

    for (const key of KEYS) {
      expect(t(key)).not.toBe('');
      expect(placeholders(t(key))).toStrictEqual(placeholders(mk[key]));
    }
  });

  it.each(LANGUAGES)('list every day and month in %s', (language) => {
    const t = translators[language];

    expect(t('dates.days').split(',')).toHaveLength(7);
    expect(t('dates.daysShort').split(',')).toHaveLength(7);
    expect(t('dates.months').split(',')).toHaveLength(12);
    expect(t('dates.monthsShort').split(',')).toHaveLength(12);
  });

  it('writes dates, counts and amounts as each language does', () => {
    expect(shortDate(translators.mk, '2026-12-01')).toBe('Вто, 1 дек');
    expect(shortDate(translators.sq, '2026-12-01')).toBe('Mar, 1 dhj');
    expect(weekdayName(translators.tr, 'Недела')).toBe('Pazar');
    expect(daysText(translators.mk, 21)).toBe('21 ден');
    expect(daysText(translators.en, 21)).toBe('21 days');
    expect(daysText(translators.en, 1)).toBe('1 day');
    expect(denars(translators.mk, 2_000.5)).toBe('2.000,50 ден.');
    expect(denars(translators.en, 2_000.5)).toBe('2,000.50 den.');
    expect(formatQuotaLeft(translators.tr, 3, 5)).toBe(
      '5 ücretsiz sorudan 3 tanesi kaldı.',
    );
  });
});

describe('language menu', () => {
  afterEach(() => {
    // eslint-disable-next-line unicorn/no-document-cookie -- jsdom has no Cookie Store API.
    document.cookie = 'finki-hub-lang=; path=/; max-age=0';
    document.documentElement.lang = '';
  });

  it('switches the page and remembers the choice', async () => {
    const user = userEvent.setup();
    render(
      <LanguageProvider language="mk">
        <LanguageMenu />
        <Greeting />
      </LanguageProvider>,
    );

    await user.click(screen.getByRole('button', { name: 'Јазик: Македонски' }));
    await user.click(screen.getByRole('menuitemradio', { name: 'Shqip' }));

    expect(screen.getByText('Fillo një bisedë')).toBeVisible();
    expect(document.cookie).toContain('finki-hub-lang=sq');
    expect(document.documentElement).toHaveAttribute('lang', 'sq');
  });
});

describe('language of a request', () => {
  it('is Macedonian until another one is chosen', async () => {
    chooseCookie();

    await expect(getChosenLanguage()).resolves.toBeUndefined();
    await expect(getLanguage()).resolves.toBe('mk');
  });

  it('comes from the cookie, unless it holds something else', async () => {
    chooseCookie('tr');

    await expect(getLanguage()).resolves.toBe('tr');

    chooseCookie('de');

    await expect(getLanguage()).resolves.toBe('mk');
  });
});
