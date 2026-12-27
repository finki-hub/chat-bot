import { describe, expect, it } from 'vitest';

import { translators } from '@/lib/i18n';
import { deriveTitle } from '@/lib/messages';

describe('deriveTitle', () => {
  it('uses the first line, trimmed', () => {
    expect(deriveTitle(translators.mk, '  Која е оценката?\nвтор ред  ')).toBe(
      'Која е оценката?',
    );
  });

  it('truncates to 60 chars with an ellipsis', () => {
    const title = deriveTitle(translators.mk, 'a'.repeat(100));

    expect(title).toHaveLength(60);
    expect(title.at(-1)).toBe('…');
  });

  it('falls back when empty', () => {
    expect(deriveTitle(translators.mk, ' '.repeat(3))).toBe('Нов разговор');
    expect(deriveTitle(translators.mk, '')).toBe('Нов разговор');
  });
});
