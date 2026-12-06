import { describe, expect, it } from 'vitest';

import { metadata as committeeMetadata } from '@/app/committee/page';
import { SITE_DESCRIPTION } from '@/lib/site-metadata';

describe('page social metadata', () => {
  it('gives the committee planner its own link preview', () => {
    expect(committeeMetadata.openGraph).toMatchObject({
      title: 'Планер за ментор и комисија · ФИНКИ Хаб / Чат',
      url: '/committee',
    });
    expect(committeeMetadata.twitter).toMatchObject({
      title: 'Планер за ментор и комисија · ФИНКИ Хаб / Чат',
    });
    expect(committeeMetadata.openGraph?.description).toBe(
      committeeMetadata.description,
    );
    expect(committeeMetadata.openGraph?.description).not.toBe(SITE_DESCRIPTION);
  });

  it('keeps the preview image on the committee page', () => {
    const images = committeeMetadata.openGraph?.images;

    expect(JSON.stringify(images)).toContain('/og-image.png');
  });
});
