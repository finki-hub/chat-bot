import type { MetadataRoute } from 'next';

import { SITE_URL } from '@/lib/site-metadata';

// Only pages a signed-out visitor can open; chats and shared links are private.
export default function sitemap(): MetadataRoute.Sitemap {
  return [{ url: `${SITE_URL}/signin` }, { url: `${SITE_URL}/committee` }];
}
