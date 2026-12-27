import type { Metadata } from 'next';

import type { Translate } from '@/lib/i18n';

export const SITE_URL = process.env['SITE_URL'] ?? 'https://chat.finki-hub.com';

const ogImage = (alt: string, image: string) => ({
  alt,
  height: 630,
  url: `${SITE_URL}${image}`,
  width: 1_200,
});

type SocialMetadata = {
  readonly description: string;
  readonly image?: string;
  readonly path?: string;
  readonly t: Translate;
  readonly title: string;
};

// Next.js replaces a parent's openGraph and twitter objects instead of merging
// them, so every page that needs its own preview must repeat the full set.
export const socialMetadata = ({
  description,
  image = '/og-image.png',
  path,
  t,
  title,
}: SocialMetadata): Pick<Metadata, 'openGraph' | 'twitter'> => ({
  openGraph: {
    description,
    images: [ogImage(title, image)],
    locale: t('app.locale'),
    siteName: t('app.title'),
    title,
    type: 'website',
    ...(path !== undefined && { url: path }),
  },
  twitter: {
    card: 'summary_large_image',
    description,
    images: [ogImage(title, image)],
    title,
  },
});
