import { describe, expect, it } from 'vitest';

import { translators } from '@/lib/i18n';
import { mk as messages } from '@/lib/locales/mk';

const t = translators.mk;

describe('provider-neutral credential copy', () => {
  it('keeps the credential button generic and removes the sponsored-only key', () => {
    expect(t('error.manageCredentials')).toBe('Додај API клуч');
    expect('error.sponsoredManageCredentials' in messages).toBe(false);
  });
});
