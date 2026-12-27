import '@testing-library/jest-dom/vitest';
import { beforeEach, vi } from 'vitest';

import { ResizeObserverStub } from '@/test/helpers/dom-stubs';

const noop = (): void => {
  // jsdom stub for DOM methods Radix UI (Select, etc.) calls but jsdom omits.
};

vi.stubGlobal('ResizeObserver', ResizeObserverStub);
vi.stubGlobal('reportError', vi.fn());

// An address or draft left by one test would open in the next.
beforeEach(() => {
  history.replaceState(null, '', '/');
  sessionStorage.clear();
});

/* eslint-disable sonarjs/class-prototype -- stub prototype methods jsdom does not implement */
Element.prototype.scrollIntoView = noop;
Element.prototype.scrollTo = noop;
Element.prototype.setPointerCapture = noop;
Element.prototype.releasePointerCapture = noop;
Element.prototype.hasPointerCapture = () => false;
/* eslint-enable sonarjs/class-prototype -- restore the rule after the stubs above */

// Pages read the language cookie; outside a request there is none.
vi.mock('next/headers', () => ({
  cookies: () => Promise.resolve(new Map()),
}));

// The language menu refreshes the page; there is no Next.js router here.
vi.mock('next/navigation', async (importOriginal) => ({
  ...(await importOriginal<object>()),
  useRouter: () => ({ refresh: vi.fn<() => void>() }),
}));
