import type { Metadata } from 'next';

export const SITE_TITLE = 'ФИНКИ Хаб / Чат';
export const SITE_DESCRIPTION =
  'Разговарај со ФИНКИ Хаб асистентот за прашања поврзани со студиите на ФИНКИ.';
export const SITE_URL = process.env['SITE_URL'] ?? 'https://chat.finki-hub.com';

const ogImage = (alt: string) => ({
  alt,
  height: 630,
  url: `${SITE_URL}/og-image.png`,
  width: 1_200,
});

type SocialMetadata = {
  readonly description: string;
  readonly path?: string;
  readonly title: string;
};

// Next.js replaces a parent's openGraph and twitter objects instead of merging
// them, so every page that needs its own preview must repeat the full set.
export const socialMetadata = ({
  description,
  path,
  title,
}: SocialMetadata): Pick<Metadata, 'openGraph' | 'twitter'> => ({
  openGraph: {
    description,
    images: [ogImage(title)],
    locale: 'mk_MK',
    siteName: 'ФИНКИ Хаб',
    title,
    type: 'website',
    ...(path !== undefined && { url: path }),
  },
  twitter: {
    card: 'summary_large_image',
    description,
    images: [ogImage(title)],
    title,
  },
});
