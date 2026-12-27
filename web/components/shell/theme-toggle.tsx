import { MoonIcon, SunIcon } from 'lucide-react';
import { useEffect, useState, useSyncExternalStore } from 'react';

import { IconButton } from '@/components/ui/icon-controls';
import { useT } from '@/lib/use-language';

type Theme = 'dark' | 'light';

const storageKey = 'theme';
const themeColors = {
  dark: '#0a0a0a',
  light: '#ffffff',
} satisfies Record<Theme, string>;

const isTheme = (value: null | string): value is Theme =>
  value === 'dark' || value === 'light';

const prefersDark = (): boolean =>
  typeof matchMedia === 'function' &&
  matchMedia('(prefers-color-scheme: dark)').matches;

const fallbackTheme = (): Theme => (prefersDark() ? 'dark' : 'light');

const readStoredThemeValue = (): null | string => {
  try {
    return localStorage.getItem(storageKey);
  } catch {
    return null;
  }
};

const writeStoredTheme = (theme: Theme): boolean => {
  try {
    localStorage.setItem(storageKey, theme);
    return true;
  } catch {
    return false;
  }
};

const readStoredTheme = (): Theme => {
  if (typeof localStorage === 'undefined') {
    return fallbackTheme();
  }

  const stored = readStoredThemeValue();
  return isTheme(stored) ? stored : fallbackTheme();
};

// Dark Reader leaves a page with this tag alone. Only the dark theme carries it,
// so the extension can still darken the light one.
const syncDarkReaderLock = (theme: Theme) => {
  const lock = document.querySelector('meta[name="darkreader-lock"]');

  if (theme === 'light') {
    lock?.remove();
  } else if (lock === null) {
    const meta = document.createElement('meta');
    meta.name = 'darkreader-lock';
    document.head.append(meta);
  }
};

const syncThemeChrome = (theme: Theme) => {
  syncDarkReaderLock(theme);
  document.documentElement.style.colorScheme = theme;
  document
    .querySelectorAll<HTMLMetaElement>('meta[name="theme-color"]')
    .forEach((meta) => {
      meta.setAttribute('content', themeColors[theme]);
    });
};

// Buttons and rows fade their colours, the rest does not, so a switch would look
// patchy. All of it changes at once while the attribute is set.
const paintTheme = (theme: Theme) => {
  const root = document.documentElement;

  if (root.dataset['kbTheme'] === theme) {
    syncThemeChrome(theme);
    return;
  }

  root.toggleAttribute('data-theme-switch', true);
  root.dataset['kbTheme'] = theme;
  syncThemeChrome(theme);
  // Reading a style applies the new colours before transitions come back.
  getComputedStyle(document.body).getPropertyValue('color');
  root.toggleAttribute('data-theme-switch', false);
};

const applyTheme = (theme: Theme) => {
  paintTheme(theme);
  writeStoredTheme(theme);
};

const subscribeToStoredTheme = (onChange: () => void) => {
  addEventListener('storage', onChange);
  return () => {
    removeEventListener('storage', onChange);
  };
};

// The server has no stored theme, so it renders none until the client reads it.
const serverTheme = (): null => null;

export const ThemeToggle = () => {
  const t = useT();

  const storedTheme = useSyncExternalStore(
    subscribeToStoredTheme,
    readStoredTheme,
    serverTheme,
  );
  const [chosenTheme, setChosenTheme] = useState<null | Theme>(null);
  const theme = chosenTheme ?? storedTheme;

  useEffect(() => {
    if (theme === null) {
      return;
    }

    applyTheme(theme);
  }, [theme]);

  const displayedTheme = theme ?? 'light';

  return (
    <IconButton
      aria-label={t('header.theme')}
      onClick={() => {
        const activeTheme = theme ?? readStoredTheme();

        setChosenTheme(activeTheme === 'dark' ? 'light' : 'dark');
      }}
      title={t('header.theme')}
    >
      {displayedTheme === 'dark' ? (
        <SunIcon
          aria-hidden="true"
          className="h-4 w-4"
        />
      ) : (
        <MoonIcon
          aria-hidden="true"
          className="h-4 w-4"
        />
      )}
    </IconButton>
  );
};
