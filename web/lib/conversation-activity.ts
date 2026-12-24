import { readStored, writeStored } from '@/lib/browser-storage';

const STORAGE_KEY = 'finkiHub.lastUsedAt';
// After this long, a question is almost always about something else.
const BREAK_MS = 3 * 60 * 60 * 1_000;

export const markUsed = (): void => {
  const now = String(Date.now());
  writeStored('localStorage', STORAGE_KEY, now);
  writeStored('sessionStorage', STORAGE_KEY, now);
};

// `tab` asks about this tab only, and a new tab has no break behind it.
export const isAfterBreak = (scope: 'browser' | 'tab'): boolean => {
  const stored = readStored(
    scope === 'tab' ? 'sessionStorage' : 'localStorage',
    STORAGE_KEY,
  );
  const usedAt = Number(stored);

  return (
    stored !== null && Number.isFinite(usedAt) && Date.now() - usedAt > BREAK_MS
  );
};
