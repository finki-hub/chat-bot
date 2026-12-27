import { describe, expect, it } from 'vitest';

import { generateMetadata } from '@/app/committee/page';
import { mk } from '@/lib/locales/mk';

const committeeMetadata = await generateMetadata();

describe('page social metadata', () => {
  it('gives the committee planner its own link preview', () => {
    expect(committeeMetadata.openGraph).toMatchObject({
      title: 'Ментор и комисија · ФИНКИ Хаб / Чат',
      url: '/committee',
    });
    expect(committeeMetadata.twitter).toMatchObject({
      title: 'Ментор и комисија · ФИНКИ Хаб / Чат',
    });
    expect(committeeMetadata.openGraph?.description).toBe(
      committeeMetadata.description,
    );
    expect(committeeMetadata.openGraph?.description).not.toBe(
      mk['app.description'],
    );
  });

  it('uses the planner preview image on the committee page', () => {
    const images = committeeMetadata.openGraph?.images;

    expect(JSON.stringify(images)).toContain('/og-committee.png');
  });
});
