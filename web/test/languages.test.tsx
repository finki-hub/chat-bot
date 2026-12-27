import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { cookies } from 'next/headers';
import { afterEach, describe, expect, it, vi } from 'vitest';

import { SharedChatScreen } from '@/components/chat/shared-chat-screen';
import { CommitteePlanner } from '@/components/committee/committee-planner';
import { LanguageMenu } from '@/components/shell/language-menu';
import { LanguageProvider } from '@/components/shell/language-provider';
import { shortDate, weekdayName } from '@/lib/calendar';
import { daysText } from '@/lib/day-text';
import { denars } from '@/lib/denars';
import { formatQuotaLeft, LANGUAGES, type TKey, translators } from '@/lib/i18n';
import { mk } from '@/lib/locales/mk';
import { getChosenLanguage, getLanguage } from '@/lib/server-language';
import { toolCallResultText } from '@/lib/tool-calls';
import { LanguageContext, useT } from '@/lib/use-language';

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

describe('texts that come with their own words', () => {
  it('writes the month of a shared chat in the chosen language', () => {
    render(
      <LanguageContext value="sq">
        <SharedChatScreen
          messages={[]}
          title="Fizika"
          updatedAt="2026-12-27T10:00:00Z"
        />
      </LanguageContext>,
    );

    expect(screen.getByTestId('shared-updated')).toHaveTextContent(
      '27 dhjetor 2026',
    );
  });

  it.each([
    ['Пронајдени извори: 6', 'Results found: 6'],
    ['Нема пронајдени страници', 'no results'],
    [
      'Дневниот лимит за веб-пребарување е достигнат',
      'The daily web search limit is reached',
    ],
  ])('translates the tool result %s', (summary, expected) => {
    expect(
      toolCallResultText(translators.en, {
        input: {},
        output: { summary },
        state: 'output-available',
        toolCallId: 'call-1',
        toolName: 'search_web',
        type: 'dynamic-tool',
      }),
    ).toBe(expected);
  });

  it('switches an error that is already on the committee page', async () => {
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementation((input) =>
        Promise.resolve(
          input === '/api/professors'
            ? Response.json([])
            : Response.json({}, { status: 404 }),
        ),
      );
    const user = userEvent.setup();
    render(
      <LanguageProvider language="mk">
        <CommitteePlanner />
      </LanguageProvider>,
    );

    await user.type(
      screen.getByLabelText(mk['committee.titleField'], { exact: false }),
      'Тема',
    );
    await user.click(
      screen.getByRole('button', { name: mk['committee.submit'] }),
    );
    await screen.findByText(mk['committee.error.notFound']);
    await user.click(screen.getByRole('button', { name: 'Јазик: Македонски' }));
    await user.click(screen.getByRole('menuitemradio', { name: 'English' }));

    expect(
      screen.getByText(translators.en('committee.error.notFound')),
    ).toBeVisible();
    fetchSpy.mockRestore();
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
