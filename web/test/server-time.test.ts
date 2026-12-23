import { describe, expect, it } from 'vitest';

import { serverTime, shortDateTime } from '@/lib/server-time';

const ISO = '2026-12-22T23:47:09.341Z';
const EPOCH = Temporal.Instant.from(ISO).epochMilliseconds;

describe('server times', () => {
  it.each([ISO, '2026-12-22T23:47:09.341', '2026-12-23T00:47:09.341+01:00'])(
    'reads %s as the same moment in any time zone',
    (value) => {
      expect(serverTime(value)).toBe(EPOCH);
    },
  );

  it('is NaN for something that is not a time', () => {
    expect(serverTime('вчера')).toBeNaN();
  });
});

describe('shortDateTime', () => {
  it('reads like 14.3.2025 9:05', () => {
    // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
    const local = new Date(2_025, 2, 14, 9, 5).toISOString();

    expect(shortDateTime(local)).toBe('14.3.2025 9:05');
    expect(shortDateTime('not a time')).toBeNull();
  });
});
