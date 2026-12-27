'use client';

import { useRouter } from 'next/navigation';
import { type ReactNode, useCallback, useState } from 'react';

import { type Language, LANGUAGE_COOKIE } from '@/lib/i18n';
import { LanguageContext, SetLanguageContext } from '@/lib/use-language';

const COOKIE_MAX_AGE_S = 31_536_000;

export const LanguageProvider = ({
  children,
  language: initialLanguage,
}: {
  readonly children: ReactNode;
  // What the server rendered the page in.
  readonly language: Language;
}) => {
  const [language, setLanguage] = useState(initialLanguage);
  const router = useRouter();
  const chooseLanguage = useCallback(
    (chosen: Language) => {
      // eslint-disable-next-line unicorn/no-document-cookie -- the Cookie Store API is missing in older browsers.
      document.cookie = `${LANGUAGE_COOKIE}=${chosen}; path=/; max-age=${String(COOKIE_MAX_AGE_S)}; samesite=lax`;
      document.documentElement.lang = chosen;
      setLanguage(chosen);
      // For the parts of the page the server renders, such as its title.
      router.refresh();
    },
    [router],
  );

  return (
    <SetLanguageContext value={chooseLanguage}>
      <LanguageContext value={language}>{children}</LanguageContext>
    </SetLanguageContext>
  );
};
