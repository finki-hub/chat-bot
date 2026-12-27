import 'server-only';
import { cookies } from 'next/headers';

import {
  DEFAULT_LANGUAGE,
  isLanguage,
  type Language,
  LANGUAGE_COOKIE,
  type Translate,
  translators,
} from '@/lib/i18n';

// Undefined until the visitor picks one.
export const getChosenLanguage = async (): Promise<Language | undefined> => {
  const jar = await cookies();
  const chosen = jar.get(LANGUAGE_COOKIE)?.value;

  return isLanguage(chosen) ? chosen : undefined;
};

export const getLanguage = async (): Promise<Language> =>
  (await getChosenLanguage()) ?? DEFAULT_LANGUAGE;

export const getT = async (): Promise<Translate> =>
  translators[await getLanguage()];

// The field that tells the API which language was picked, if any.
export const chosenLanguageField = async (): Promise<{
  language?: Language;
}> => {
  const language = await getChosenLanguage();

  return language === undefined ? {} : { language };
};
