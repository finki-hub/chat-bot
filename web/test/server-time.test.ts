import { describe, expect, it } from 'vitest';

import { serverTime } from '@/lib/server-time';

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
