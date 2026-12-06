import type { MetadataRoute } from 'next';

const SITE_URL = process.env['SITE_URL'] ?? 'https://chat.finki-hub.com';

// Only pages a signed-out visitor can open; chats and shared links are private.
export default function sitemap(): MetadataRoute.Sitemap {
  return [{ url: `${SITE_URL}/signin` }, { url: `${SITE_URL}/committee` }];
}
