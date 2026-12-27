import type { CaptureResult, PostHogConfig } from 'posthog-js';
import type * as PostHogModule from 'posthog-js';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

type InitPostHog = (key: string, config: Partial<PostHogConfig>) => void;

const posthog = vi.hoisted(() => ({
  capture:
    vi.fn<
      (event: string, properties: Readonly<Record<string, unknown>>) => void
    >(),
  init: vi.fn<InitPostHog>(),
  register: vi.fn<(properties: Readonly<Record<string, string>>) => void>(),
}));

vi.mock('posthog-js', () => ({ posthog }));
vi.mock('@/lib/user', () => ({ getAnonUserId: () => 'anonymous-user' }));

const ANONYMOUS_ID = 'anonymous-user';
const MODEL = 'catalog-model';
const RESPONSE_ID = 'opaque-response';

const importInstrumentation = async (): Promise<void> => {
  await import('@/instrumentation-client');
  // PostHog loads in a task after the page.
  await new Promise((resolve) => {
    setTimeout(resolve, 0);
  });
  await vi.dynamicImportSettled();
};

type BeforeSend = (event: CaptureResult) => CaptureResult | null;

const importBeforeSend = async (): Promise<BeforeSend> => {
  await importInstrumentation();
  const beforeSend = posthog.init.mock.calls[0]?.[1].before_send;
  if (typeof beforeSend !== 'function') {
    throw new TypeError('Missing before_send');
  }

  return beforeSend;
};

describe('client instrumentation', () => {
  beforeEach(() => {
    vi.resetModules();
    vi.stubEnv('NEXT_PUBLIC_POSTHOG_KEY', 'test-key');
    posthog.init.mockClear();
    posthog.register.mockClear();
    history.replaceState({}, '', '/');
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    history.replaceState({}, '', '/');
  });

  it('does not initialize PostHog on a shared conversation route', async () => {
    history.replaceState({}, '', '/share/secret-token');

    await importInstrumentation();

    expect(posthog.init).not.toHaveBeenCalled();
    expect(posthog.register).not.toHaveBeenCalled();
  });

  it('disables automatic content capture and strips SDK URL enrichment from explicit events', async () => {
    await importInstrumentation();
    const config = posthog.init.mock.calls[0]?.[1];

    /* eslint-disable camelcase -- PostHog SDK field names. */
    expect(config).toMatchObject({
      advanced_disable_flags: true,
      autocapture: false,
      capture_dead_clicks: false,
      capture_exceptions: false,
      capture_heatmaps: false,
      capture_pageleave: false,
      capture_pageview: 'history_change',
      capture_performance: {
        network_timing: false,
        web_vitals: true,
        web_vitals_attribution: false,
      },
      disable_conversations: true,
      disable_external_dependency_loading: true,
      disable_session_recording: true,
      disable_surveys: true,
      logs: { captureConsoleLogs: false },
      persistence: 'memory',
      person_profiles: 'never',
      rageclick: false,
    });

    const beforeSend = config?.before_send;
    if (typeof beforeSend !== 'function') {
      throw new TypeError('Missing before_send');
    }
    const sentinel =
      'https://host/private?key=sk-secret&email=person@example.test';
    for (const name of ['answer_copied', 'chat_regenerated', 'chat_stopped']) {
      const result = beforeSend({
        event: name,
        properties: {
          $current_url: sentinel,
          $pathname: '/private',
          $referrer: sentinel,
          $set_once: { $initial_current_url: sentinel },
          distinct_id: ANONYMOUS_ID,
          inference_model: MODEL,
          response_id: RESPONSE_ID,
          utm_source: sentinel,
        },
        uuid: 'event-id',
      });

      expect(result?.event).toBe(name);
      expect(result?.properties).toStrictEqual({
        $geoip_disable: true,
        distinct_id: ANONYMOUS_ID,
        inference_model: MODEL,
        response_id: RESPONSE_ID,
      });
      expect(JSON.stringify(result)).not.toContain(sentinel);
    }
    /* eslint-enable camelcase -- PostHog SDK field names. */
    history.replaceState({}, '', '/share/private');

    expect(
      beforeSend({ event: 'chat_stopped', properties: {}, uuid: 'event-id' }),
    ).toBeNull();
  });

  it('keeps the properties each captured event sends and drops the rest', async () => {
    await importInstrumentation();
    const beforeSend = posthog.init.mock.calls[0]?.[1].before_send;
    if (typeof beforeSend !== 'function') {
      throw new TypeError('Missing before_send');
    }
    /* eslint-disable camelcase -- PostHog event property names are snake_case. */
    const common = {
      $session_id: 'session',
      app_revision: 'a'.repeat(40),
      distinct_id: ANONYMOUS_ID,
      service: 'chat-bot-web',
    };
    const events: Readonly<Record<string, Readonly<Record<string, unknown>>>> =
      {
        $web_vitals: {
          $web_vitals_CLS_value: 0.1,
          $web_vitals_FCP_value: 900,
          $web_vitals_INP_value: 120,
          $web_vitals_LCP_value: 1_500,
        },
        answer_copied: {
          inference_model: MODEL,
          response_id: RESPONSE_ID,
        },
        chat_regenerated: {
          inference_model: MODEL,
          message_index: 3,
          response_id: RESPONSE_ID,
        },
        chat_stopped: {
          inference_model: MODEL,
          response_id: RESPONSE_ID,
          trigger: 'user',
        },
        citation_clicked: { citation_ref: 2, source_count: 4 },
        conversation_exported: { message_count: 6 },
        follow_up_clicked: {
          position: 1,
          response_id: RESPONSE_ID,
          suggestion_count: 3,
        },
        question_edited: { message_count: 6, message_index: 2 },
        sources_opened: { response_id: RESPONSE_ID, source_count: 4 },
      };

    for (const [name, properties] of Object.entries(events)) {
      const result = beforeSend({
        event: name,
        properties: {
          ...common,
          $ip: '192.0.2.1',
          $web_vitals_LCP_event: { attribution: { target: 'div.private' } },
          // Another event's property is dropped unless this event sends it.
          message_count: 9,
          unknown_key: 'dropped',
          ...properties,
        },
        uuid: 'event-id',
      });

      expect(result?.properties).toStrictEqual({
        ...common,
        ...properties,
        $geoip_disable: true,
      });
    }

    for (const name of ['$autocapture', '$exception', 'other']) {
      expect(
        beforeSend({
          event: name,
          properties: { distinct_id: ANONYMOUS_ID },
          uuid: 'event-id',
        }),
      ).toBeNull();
    }
    /* eslint-enable camelcase -- end of PostHog snake_case properties. */
  });

  it.each([
    ['advanced_disable_feature_flags', true],
    ['api_host', 'https://eu.i.posthog.com'],
    ['bootstrap', { distinctID: ANONYMOUS_ID }],
    ['disable_capture_url_hashes', true],
    ['disable_scroll_properties', true],
    ['disable_web_experiments', true],
    ['respect_dnt', true],
    ['save_campaign_params', false],
    ['save_referrer', false],
  ])('sets the %s option', async (option, value) => {
    await importInstrumentation();

    expect(posthog.init.mock.calls[0]?.[1]).toHaveProperty([option], value);
  });

  it('sends privacy-reduced pageviews and web vitals with the host', async () => {
    const beforeSend = await importBeforeSend();
    /* eslint-disable camelcase -- PostHog event property names are snake_case. */
    for (const name of ['$pageview', '$web_vitals']) {
      const result = beforeSend({
        event: name,
        properties: {
          $current_url:
            'https://chat.example/committee/0f8fad5b-d9cb-469f-a165-70867728950e/1234?email=person@example.test#frag',
          $host: 'chat.example',
          $pathname: '/committee/0f8fad5b-d9cb-469f-a165-70867728950e/1234',
          $referrer: 'https://other.example/?q=secret',
          $title: 'private title',
          distinct_id: ANONYMOUS_ID,
        },
        uuid: 'event-id',
      });

      expect(result?.properties).toStrictEqual({
        $current_url: 'https://chat.example/committee/:id/:id',
        $geoip_disable: true,
        $host: 'chat.example',
        $pathname: '/committee/:id/:id',
        distinct_id: ANONYMOUS_ID,
        ...(name === '$pageview' && { referrer_kind: 'direct' }),
      });
    }

    expect(
      beforeSend({
        event: '$pageview',
        properties: { $current_url: 'https://chat.example/share/token' },
        uuid: 'event-id',
      }),
    ).toBeNull();
    expect(
      beforeSend({
        event: '$pageview',
        properties: { $current_url: 'https://chat.example/?c=conversation-id' },
        uuid: 'event-id',
      })?.properties,
    ).toStrictEqual({
      $current_url: 'https://chat.example/',
      $geoip_disable: true,
      referrer_kind: 'direct',
    });
    /* eslint-enable camelcase -- end of PostHog snake_case properties. */
  });

  it.each(['', ' '.repeat(3)])(
    'falls back to the default host when it is %j',
    async (value) => {
      vi.stubEnv('NEXT_PUBLIC_POSTHOG_HOST', value);

      await importInstrumentation();

      expect(posthog.init.mock.calls[0]?.[1].api_host).toBe(
        'https://eu.i.posthog.com',
      );
    },
  );

  it('uses a configured host trimmed', async () => {
    vi.stubEnv('NEXT_PUBLIC_POSTHOG_HOST', ' https://ph.example ');

    await importInstrumentation();

    expect(posthog.init.mock.calls[0]?.[1].api_host).toBe('https://ph.example');
  });

  it('registers the build revision when one is available', async () => {
    vi.stubEnv('APP_REVISION', 'b'.repeat(40));

    await importInstrumentation();

    expect(posthog.register).toHaveBeenCalledWith({
      // eslint-disable-next-line camelcase -- PostHog event property name.
      app_revision: 'b'.repeat(40),
      service: 'chat-bot-web',
    });
  });

  it('drops shared-route events', async () => {
    await importInstrumentation();
    const config = posthog.init.mock.calls[0]?.[1];
    const beforeSend = config?.before_send;
    if (typeof beforeSend !== 'function') {
      throw new TypeError('PostHog before_send hook was not configured');
    }
    /* eslint-disable camelcase -- PostHog event property names are snake_case. */
    const event: CaptureResult = {
      event: 'chat_stopped',
      properties: {
        $current_url: 'http://localhost:3000/share/secret-token',
      },
      uuid: 'event-id',
    };
    /* eslint-enable camelcase -- end of PostHog snake_case properties. */

    const result = beforeSend(event);

    expect(result).toBeNull();
  });

  it('sends uncaught errors redacted, and never from a shared conversation', async () => {
    const addEventListener = vi.spyOn(globalThis, 'addEventListener');
    const beforeSend = await importBeforeSend();
    const registered = addEventListener.mock.calls.map(([type]) => type);

    expect(registered).toContain('error');
    expect(registered).toContain('unhandledrejection');

    addEventListener.mockRestore();

    /* eslint-disable camelcase -- PostHog wire fields. */
    const exception = {
      $exception_list: [{ type: 'TypeError', value: 'private message' }],
      $exception_message: 'private message',
      distinct_id: ANONYMOUS_ID,
    };
    const event = {
      event: '$exception',
      properties: exception,
      uuid: 'event-id',
    };

    expect(beforeSend({ ...event })?.properties).toStrictEqual({
      $exception_fingerprint: 'chat-bot-web:TypeError',
      $exception_list: [
        {
          mechanism: { handled: false, synthetic: false },
          type: 'TypeError',
          value: 'Redacted',
        },
      ],
      $geoip_disable: true,
      distinct_id: ANONYMOUS_ID,
    });

    /* eslint-enable camelcase -- end of PostHog wire fields. */
    history.replaceState({}, '', '/share/secret-token');

    expect(beforeSend({ ...event, properties: exception })).toBeNull();
  });

  it('captures a dispatched error, except from a shared conversation', async () => {
    // The other tests' listeners stay on the window, so this one has its own.
    const target = new EventTarget();
    const addEventListener = vi
      .spyOn(globalThis, 'addEventListener')
      .mockImplementation(
        (...args: Parameters<typeof target.addEventListener>) => {
          target.addEventListener(...args);
        },
      );
    const beforeSend = await importBeforeSend();
    addEventListener.mockRestore();
    posthog.capture.mockClear();
    const error = new TypeError('private message');
    // eslint-disable-next-line unicorn/no-error-property-assignment -- A stack in the built site.
    error.stack = `TypeError: private message\n    at run (${location.origin}/_next/static/chunks/a.js:1:2)`;

    target.dispatchEvent(new ErrorEvent('error', { error }));

    expect(posthog.capture).toHaveBeenCalledOnce();

    const [event, properties] = posthog.capture.mock.calls[0] ?? [];
    const send = () =>
      beforeSend({
        event: event ?? '',
        properties: { ...properties },
        uuid: 'event-id',
      });

    expect(event).toBe('$exception');
    expect(send()?.properties).toMatchObject({
      // eslint-disable-next-line camelcase -- PostHog wire field.
      $exception_fingerprint: 'chat-bot-web:TypeError:chunk:run',
    });
    expect(JSON.stringify(send())).not.toContain('private message');

    history.replaceState({}, '', '/share/secret-token');

    expect(send()).toBeNull();
  });

  it('filters enrichment through the installed SDK capture pipeline', async () => {
    await importInstrumentation();
    const config = posthog.init.mock.calls[0]?.[1];
    vi.stubGlobal(
      'fetch',
      vi.fn<typeof fetch>().mockResolvedValue(Response.json({})),
    );
    const xhrSend = vi
      .spyOn(XMLHttpRequest.prototype, 'send')
      .mockImplementation(() => {});
    const { PostHog } =
      await vi.importActual<typeof PostHogModule>('posthog-js');
    const sdk = new PostHog();
    /* eslint-disable camelcase -- PostHog SDK field names. */
    sdk.init('test-key', {
      ...config,
      advanced_disable_flags: true,
      disable_external_dependency_loading: true,
    });
    const sentinel = 'private@example.test';
    history.replaceState({}, '', `/private?email=${sentinel}`);
    sdk.register({ private_content: sentinel, service: 'chat-bot-web' });
    const event = sdk.capture(
      'chat_stopped',
      { inference_model: MODEL, response_id: RESPONSE_ID },
      { send_instantly: true },
    );

    expect(event?.properties).toMatchObject({
      $geoip_disable: true,
      inference_model: MODEL,
      response_id: RESPONSE_ID,
      service: 'chat-bot-web',
    });
    expect(JSON.stringify(event)).not.toContain(sentinel);
    expect(event?.properties).not.toHaveProperty('$current_url');
    // The bootstrapped anonymous id survives memory persistence.
    expect(sdk.get_distinct_id()).toBe(ANONYMOUS_ID);
    expect(event?.properties).toMatchObject({ distinct_id: ANONYMOUS_ID });
    expect(event?.properties).not.toHaveProperty('$set_once');
    expect(sdk.config.autocapture).toBe(false);
    expect(sdk.config.disable_session_recording).toBe(true);
    expect(sdk.sessionRecordingStarted()).toBe(false);

    history.replaceState({}, '', '/share/private');

    expect(sdk.capture('chat_stopped')).toBeUndefined();

    sdk.opt_out_capturing();
    await sdk.shutdown();
    xhrSend.mockRestore();
    vi.unstubAllGlobals();
    /* eslint-enable camelcase -- PostHog SDK field names. */
  });
});
