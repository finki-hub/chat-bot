import { useSyncExternalStore } from 'react';

import { localToday } from '@/lib/calendar';

const unsubscribe = (): void => undefined;

// Nothing announces a new day; the date is read again on each render.
const subscribe = (): (() => void) => unsubscribe;

const todayInBrowser = (): string => localToday();

const noDateOnServer = (): null => null;

// Today's date in the browser, or null while the server renders: the server's
// clock and time zone can put it on another day than the student.
export const useToday = (): null | string =>
  useSyncExternalStore(subscribe, todayInBrowser, noDateOnServer);
