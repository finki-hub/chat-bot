import { expect, test } from 'vitest';

import { readAt } from '@/lib/consultation-fields';

test('writes the time slots were read the Macedonian way', () => {
  expect(readAt('2026-12-12T21:40+01:00')).toBe('12.12., 21:40');
});
