import { beforeEach, describe, expect, it, vi } from 'vitest';

const client = vi.hoisted(() => ({
  capture: vi.fn<(...args: readonly unknown[]) => void>(),
  // eslint-disable-next-line camelcase -- PostHog SDK method name.
  get_distinct_id: () => 'posthog-id',
  // eslint-disable-next-line camelcase -- PostHog SDK method name.
  get_session_id: () => 'session',
}));

vi.mock('@/lib/posthog-client', () => ({ startPostHog: () => client }));
vi.mock('@/lib/user', () => ({ getAnonUserId: () => 'anonymous-user' }));

const settle = async (): Promise<void> => {
  await new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
  await vi.dynamicImportSettled();
};

describe('analytics', () => {
  beforeEach(() => {
    vi.resetModules();
    client.capture.mockClear();
  });

  it('sends what happened before PostHog loaded, with its own time', async () => {
    const { analytics, startAnalytics } = await import('@/lib/analytics');
    startAnalytics('key');
    analytics.capture('question_queued');

    expect(client.capture).not.toHaveBeenCalled();
    expect(analytics.distinctId()).toBe('anonymous-user');
    expect(analytics.sessionId()).toBeUndefined();

    await settle();

    expect(client.capture).toHaveBeenCalledExactlyOnceWith(
      'question_queued',
      undefined,
      { timestamp: expect.any(Date) as Date },
    );
    expect(analytics.distinctId()).toBe('posthog-id');
    expect(analytics.sessionId()).toBe('session');
  });

  it('keeps nothing when analytics is off', async () => {
    const { analytics, startAnalytics } = await import('@/lib/analytics');
    analytics.capture('question_queued');

    expect(analytics.distinctId()).toBeUndefined();

    startAnalytics('key');
    await settle();

    expect(client.capture).not.toHaveBeenCalled();
  });
});
