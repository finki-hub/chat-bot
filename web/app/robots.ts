import type { MetadataRoute } from 'next';

import { SITE_URL } from '@/lib/site-metadata';

export default function robots(): MetadataRoute.Robots {
  return {
    // Shared chats stay crawlable so crawlers see their noindex tag.
    rules: { allow: '/', disallow: '/api/', userAgent: '*' },
    sitemap: `${SITE_URL}/sitemap.xml`,
  };
}
