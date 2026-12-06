import type { Metadata, Viewport } from 'next';
import type { ReactNode } from 'react';

import { Inter, JetBrains_Mono as JetBrainsMono } from 'next/font/google';
import Script from 'next/script';

import './globals.css';

import { Providers } from '@/app/providers';
import { t } from '@/lib/i18n';

// Self-hosted at build time, so visitors never contact Google Fonts.
const inter = Inter({
  subsets: ['latin', 'cyrillic'],
  variable: '--font-inter',
});
const jetBrainsMono = JetBrainsMono({
  subsets: ['latin', 'cyrillic'],
  variable: '--font-jetbrains-mono',
});

const TITLE = 'ФИНКИ Хаб / Чат';
const DESCRIPTION =
  'Разговарај со ФИНКИ Хаб асистентот за прашања поврзани со студиите на ФИНКИ.';
const SITE_URL = process.env['SITE_URL'] ?? 'https://chat.finki-hub.com';
const OG_IMAGE = {
  alt: TITLE,
  height: 630,
  url: `${SITE_URL}/og-image.png`,
  width: 1_200,
};
const LIGHT_THEME_COLOR = '#ffffff';
const DARK_THEME_COLOR = '#0a0a0a';

// Each public page sets its own canonical URL; a shared one would point the
// sign-in and committee pages at the home page, which only redirects.
export const metadata: Metadata = {
  authors: [{ name: 'ФИНКИ Хаб' }],
  description: DESCRIPTION,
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
  openGraph: {
    description: DESCRIPTION,
    images: [OG_IMAGE],
    locale: 'mk_MK',
    siteName: 'ФИНКИ Хаб',
    title: TITLE,
    type: 'website',
  },
  title: { default: TITLE, template: `%s · ${TITLE}` },
  twitter: {
    card: 'summary_large_image',
    description: DESCRIPTION,
    images: [OG_IMAGE],
    title: TITLE,
  },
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
  } catch {}
})();`;

const RootLayout = ({ children }: Readonly<{ children: ReactNode }>) => (
  <html
    className={`${inter.variable} ${jetBrainsMono.variable}`}
    lang="mk"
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
      <Providers>{children}</Providers>
    </body>
  </html>
);

export default RootLayout;
