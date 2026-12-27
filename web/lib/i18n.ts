import { en } from '@/lib/locales/en';
import { mk } from '@/lib/locales/mk';
import { sq } from '@/lib/locales/sq';
import { tr } from '@/lib/locales/tr';

export const LANGUAGES = ['mk', 'en', 'sq', 'tr'] as const;

export type Language = (typeof LANGUAGES)[number];

export const languageNames: Record<Language, string> = {
  en: 'English',
  mk: 'Македонски',
  sq: 'Shqip',
  tr: 'Türkçe',
};

export type TKey = keyof typeof mk;

export type Translate = (key: TKey) => string;

export const DEFAULT_LANGUAGE: Language = 'mk';

// A cookie, so the server renders pages in the chosen language.
export const LANGUAGE_COOKIE = 'finki-hub-lang';

const dictionaries: Record<Language, Record<TKey, string>> = {
  en,
  mk,
  sq,
  tr,
};

export const isLanguage = (value: unknown): value is Language =>
  typeof value === 'string' && Object.hasOwn(dictionaries, value);

const isKey = (value: string): value is TKey => Object.hasOwn(mk, value);

const translatorFor =
  (language: Language): Translate =>
  (key) =>
    dictionaries[language][key];

// Made once per language, so effects and memos can depend on them.
export const translators: Record<Language, Translate> = {
  en: translatorFor('en'),
  mk: translatorFor('mk'),
  sq: translatorFor('sq'),
  tr: translatorFor('tr'),
};

// Puts values in a text's placeholders, as in "Continue with {provider}".
export const fill = (
  text: string,
  values: Readonly<Record<string, string>>,
): string =>
  text.replaceAll(
    /\{(?<name>\w+)\}/gu,
    (placeholder: string, name: string) => values[name] ?? placeholder,
  );

// One of the names a text lists with commas, such as the months.
export const listItem = (text: string, index: number): string =>
  text.split(',')[index] ?? '';

// Macedonian counts 21 like 1; the other languages do not.
export const isSingular = (t: Translate, count: number): boolean =>
  t === translators.mk ? count % 10 === 1 && count % 100 !== 11 : count === 1;

// Span keys are the API's internal `timed(...)` stage names; a stage added
// server-side later shows its raw key.
export const formatSpanLabel = (t: Translate, key: string): string => {
  const spanKey = `span.${key}`;

  return isKey(spanKey) ? t(spanKey) : key;
};

export const formatQuotaLeft = (
  t: Translate,
  remaining: number,
  limit: number,
): string =>
  fill(t('quota.left'), { limit: String(limit), remaining: String(remaining) });
