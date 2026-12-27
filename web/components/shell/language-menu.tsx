'use client';

import { Languages } from 'lucide-react';

import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { IconButton } from '@/components/ui/icon-controls';
import { isLanguage, languageNames, LANGUAGES } from '@/lib/i18n';
import { useLanguage, useSetLanguage, useT } from '@/lib/use-language';

export const LanguageOptions = () => {
  const language = useLanguage();
  const setLanguage = useSetLanguage();

  return (
    <DropdownMenuRadioGroup
      onValueChange={(value) => {
        if (isLanguage(value)) {
          setLanguage(value);
        }
      }}
      value={language}
    >
      {LANGUAGES.map((option) => (
        <DropdownMenuRadioItem
          className="pointer-coarse:min-h-11"
          key={option}
          lang={option}
          value={option}
        >
          {languageNames[option]}
        </DropdownMenuRadioItem>
      ))}
    </DropdownMenuRadioGroup>
  );
};

export const LanguageMenu = () => {
  const t = useT();
  const language = useLanguage();

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <IconButton
          aria-label={`${t('header.language')}: ${languageNames[language]}`}
          title={t('header.language')}
        >
          <Languages
            aria-hidden="true"
            className="h-4 w-4"
          />
        </IconButton>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end">
        <LanguageOptions />
      </DropdownMenuContent>
    </DropdownMenu>
  );
};
