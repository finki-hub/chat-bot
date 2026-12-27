import { describe, expect, it } from 'vitest';

import { formatDuration } from '@/lib/duration';
import { translators } from '@/lib/i18n';

describe('formatDuration', () => {
  it('renders sub-second values in milliseconds', () => {
    expect(formatDuration(translators.mk, 0)).toBe('0\u{A0}мс');
    expect(formatDuration(translators.mk, 850)).toBe('850\u{A0}мс');
    expect(formatDuration(translators.mk, 999)).toBe('999\u{A0}мс');
  });

  it('rounds fractional milliseconds', () => {
    expect(formatDuration(translators.mk, 123.4)).toBe('123\u{A0}мс');
    expect(formatDuration(translators.mk, 123.6)).toBe('124\u{A0}мс');
  });

  it('renders one-second-and-above values in seconds with one decimal', () => {
    expect(formatDuration(translators.mk, 1_000)).toBe('1,0\u{A0}с');
    expect(formatDuration(translators.mk, 2_345)).toBe('2,3\u{A0}с');
    expect(formatDuration(translators.mk, 12_000)).toBe('12,0\u{A0}с');
    expect(formatDuration(translators.en, 2_345)).toBe('2.3\u{A0}s');
  });
});
