import { useSyncExternalStore } from 'react';

import { localNow } from '@/lib/calendar';

const unsubscribe = (): void => undefined;

// Nothing announces a new minute; the time is read again on each render.
const subscribe = (): (() => void) => unsubscribe;

const nowInBrowser = (): string => localNow();

const noTimeOnServer = (): null => null;

// The browser's date and minute as YYYY-MM-DDTHH:MM, or null while the server
// renders: the server's clock and time zone can put it on another day than the
// student.
export const useNow = (): null | string =>
  useSyncExternalStore(subscribe, nowInBrowser, noTimeOnServer);
