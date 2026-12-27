'use client';

import { createContext, use } from 'react';

import {
  DEFAULT_LANGUAGE,
  type Language,
  type Translate,
  translators,
} from '@/lib/i18n';

export const LanguageContext = createContext<Language>(DEFAULT_LANGUAGE);

export const SetLanguageContext = createContext<(language: Language) => void>(
  () => {},
);

export const useSetLanguage = (): ((language: Language) => void) =>
  use(SetLanguageContext);

export const useLanguage = (): Language => use(LanguageContext);

export const useT = (): Translate => translators[useLanguage()];
