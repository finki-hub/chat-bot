import { describe, expect, it } from 'vitest';

import { localNow, localToday } from '@/lib/calendar';

// eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
const at = (iso: string): Date => new Date(iso);

describe('the time at the faculty', () => {
  it('follows the clock in Skopje, in winter and in summer', () => {
    expect(localNow(at('2026-12-24T23:05:00Z'))).toBe('2026-12-25T00:05');
    expect(localNow(at('2026-07-01T21:30:00Z'))).toBe('2026-07-01T23:30');
    expect(localToday(at('2026-07-01T22:30:00Z'))).toBe('2026-07-02');
  });
});
