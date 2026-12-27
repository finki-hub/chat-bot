import type { Metadata, Viewport } from 'next';
import type { ReactNode } from 'react';

import { Inter, JetBrains_Mono as JetBrainsMono } from 'next/font/google';
import Script from 'next/script';

import { Providers } from '@/app/providers';

import './globals.css';

import { translators } from '@/lib/i18n';
import { getLanguage, getT } from '@/lib/server-language';
import { SITE_URL, socialMetadata } from '@/lib/site-metadata';

// Self-hosted at build time, so visitors never contact Google Fonts.
const inter = Inter({
  subsets: ['latin', 'cyrillic'],
  variable: '--font-inter',
});
const jetBrainsMono = JetBrainsMono({
  subsets: ['latin', 'cyrillic'],
  variable: '--font-jetbrains-mono',
});

const LIGHT_THEME_COLOR = '#ffffff';
const DARK_THEME_COLOR = '#0a0a0a';

// Each public page sets its own canonical URL; a shared one would point the
// sign-in and committee pages at the home page, which only redirects.
export const generateMetadata = async (): Promise<Metadata> => {
  const t = await getT();
  const title = t('app.pageTitle');
  const description = t('app.description');

  return {
    authors: [{ name: t('app.title') }],
    description,
    icons: {
      apple: { sizes: '180x180', url: '/apple-touch-icon.png' },
      icon: [
        { sizes: '96x96', type: 'image/png', url: '/favicon-96x96.png' },
        { type: 'image/svg+xml', url: '/favicon.svg' },
      ],
      shortcut: '/favicon.ico',
    },
    manifest: '/site.webmanifest',
    metadataBase: new URL(SITE_URL),
    ...socialMetadata({ description, t, title }),
    title: { default: title, template: `%s · ${title}` },
  };
};

export const viewport: Viewport = {
  themeColor: [
    { color: LIGHT_THEME_COLOR, media: '(prefers-color-scheme: light)' },
    { color: DARK_THEME_COLOR, media: '(prefers-color-scheme: dark)' },
  ],
  viewportFit: 'cover',
};

const noFlashTheme = `(() => {
  try {
    const themeColors = { dark: '${DARK_THEME_COLOR}', light: '${LIGHT_THEME_COLOR}' };
    const stored = localStorage.getItem('theme');
    const theme =
      stored === 'dark' || stored === 'light'
        ? stored
        : typeof matchMedia === 'function' && matchMedia('(prefers-color-scheme: dark)').matches
          ? 'dark'
          : 'light';
    const root = document.documentElement;
    root.dataset.kbTheme = theme;
    root.style.colorScheme = theme;
    document
      .querySelectorAll('meta[name="theme-color"]')
      .forEach((meta) => {
        meta.setAttribute('content', themeColors[theme]);
      });
    // Dark Reader would recolour the site's own dark theme.
    if (theme === 'dark') {
      const lock = document.createElement('meta');
      lock.name = 'darkreader-lock';
      document.head.append(lock);
    }
  } catch {}
})();`;

const RootLayout = async ({ children }: Readonly<{ children: ReactNode }>) => {
  const language = await getLanguage();
  const t = translators[language];

  return (
    <html
      className={`${inter.variable} ${jetBrainsMono.variable}`}
      lang={language}
      suppressHydrationWarning
    >
      <head>
        <Script
          id="no-flash-theme"
          strategy="beforeInteractive"
        >
          {noFlashTheme}
        </Script>
      </head>
      <body className="pl-[env(safe-area-inset-left)] pr-[env(safe-area-inset-right)]">
        <a
          className="pointer-events-none fixed left-[max(1rem,env(safe-area-inset-left))] top-[max(1rem,env(safe-area-inset-top))] z-50 -translate-y-24 rounded-md border border-border bg-background px-4 py-2 text-sm font-medium text-foreground opacity-0 shadow-none transition-[transform,opacity,box-shadow] focus:pointer-events-auto focus:translate-y-0 focus:opacity-100 focus:shadow-lg focus:outline-none focus:ring-2 focus:ring-ring"
          href="#main-content"
        >
          {t('navigation.skipToContent')}
        </a>
        <Providers language={language}>{children}</Providers>
      </body>
    </html>
  );
};

export default RootLayout;
