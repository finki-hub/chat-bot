import type { MetadataRoute } from 'next';

const SITE_URL = process.env['SITE_URL'] ?? 'https://chat.finki-hub.com';

export default function robots(): MetadataRoute.Robots {
  return {
    // Shared chats stay crawlable so crawlers see their noindex tag.
    rules: { allow: '/', disallow: '/api/', userAgent: '*' },
    sitemap: `${SITE_URL}/sitemap.xml`,
  };
}
