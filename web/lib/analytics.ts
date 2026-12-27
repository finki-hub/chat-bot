import type { posthog } from 'posthog-js';

import { fireAndForget } from '@/lib/async';
import { observeErrors } from '@/lib/browser-errors';
import { getAnonUserId } from '@/lib/user';

type Properties = Record<string, unknown>;

// PostHog is large, so it loads only after the page. Until then events wait
// here with the time they happened.
const state: {
  client: null | typeof posthog;
  started: boolean;
  waiting: Array<{ event: string; properties?: Properties; timestamp: Date }>;
} = { client: null, started: false, waiting: [] };

const capture = (event: string, properties?: Properties): void => {
  if (state.client !== null) {
    state.client.capture(event, properties);
  } else if (state.started) {
    // eslint-disable-next-line unicorn/prefer-temporal -- PostHog takes a Date.
    state.waiting.push({ event, properties, timestamp: new Date() });
  }
};

const distinctId = (): string | undefined => {
  if (state.client !== null) {
    return state.client.get_distinct_id();
  }

  try {
    // PostHog starts with this same id.
    return state.started ? getAnonUserId() : undefined;
  } catch {
    // storage blocked
    return undefined;
  }
};

export const analytics = {
  capture,
  distinctId,
  sessionId: (): string | undefined => state.client?.get_session_id(),
};

const load = async (key: string): Promise<void> => {
  try {
    const { startPostHog } = await import('@/lib/posthog-client');
    state.client = startPostHog(key);
  } catch (error: unknown) {
    // Nothing will send them, so stop collecting.
    state.started = false;
    state.waiting = [];
    throw error;
  }

  for (const { event, properties, timestamp } of state.waiting.splice(0)) {
    state.client.capture(event, properties, { timestamp });
  }
};

export const startAnalytics = (key: string): void => {
  state.started = true;
  // Dropped on shared conversations by before_send, like every other event.
  observeErrors(globalThis, (properties) => {
    capture('$exception', properties);
  });

  // A task of its own, so the page's first drawing comes before it.
  const loadSoon = (): void => {
    setTimeout(() => {
      fireAndForget(load(key));
    }, 0);
  };

  if (document.readyState === 'complete') {
    loadSoon();
  } else {
    addEventListener('load', loadSoon, { once: true });
  }
};
