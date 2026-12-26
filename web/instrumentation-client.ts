// The app uses iterator helpers, which Safari before 18.4 lacks. This file runs
// before the rest of the app.
import 'core-js/stable/iterator';
import { posthog } from 'posthog-js';
// Bundles the web vitals observers, so they work without PostHog loading
// external scripts.
import 'posthog-js/dist/web-vitals';

import { observeErrors, sanitizeException } from '@/lib/browser-errors';
import { pageviewReferrerKind } from '@/lib/referrer-kind';
import { getAnonUserId } from '@/lib/user';

const SHARED_CONVERSATION_PATH_PREFIX = '/share/';
const DEFAULT_POSTHOG_HOST = 'https://eu.i.posthog.com';
const ID_PLACEHOLDER = ':id';
// Plain route words only; conversation ids, UUIDs, share tokens, numbers and
// anything encoded or otherwise unusual are replaced by a placeholder.
const ROUTE_WORD_PATTERN = /^[a-z]+(?:-[a-z]+)*$/iu;
const MAX_ROUTE_WORD_LENGTH = 20;

// SDK transport/session identifiers and properties registered on every event.
const COMMON_PROPERTIES = [
  '$browser',
  '$browser_version',
  '$device_id',
  '$device_type',
  '$insert_id',
  '$is_identified',
  '$lib',
  '$lib_version',
  '$os',
  '$os_version',
  '$process_person_profile',
  '$screen_height',
  '$screen_width',
  '$session_id',
  '$time',
  '$viewport_height',
  '$viewport_width',
  '$window_id',
  'app_revision',
  'distinct_id',
  'service',
  'token',
];

// The only events sent, each with the explicit metadata its capture call sets.
// Everything else the SDK adds (full URLs, referrers, campaign values,
// persisted initial-person properties, web vitals attribution) is dropped.
/* eslint-disable camelcase -- PostHog event names are snake_case. */
const EVENT_PROPERTIES = new Map(
  Object.entries({
    $exception: [],
    $pageview: ['$current_url', '$host', '$pathname'],
    $web_vitals: [
      '$current_url',
      '$host',
      '$pathname',
      ...['CLS', 'FCP', 'INP', 'LCP'].map(
        (metric) => `$web_vitals_${metric}_value`,
      ),
    ],
    answer_copied: ['inference_model', 'response_id'],
    chat_regenerated: ['inference_model', 'message_index', 'response_id'],
    chat_stopped: ['inference_model', 'response_id', 'trigger'],
    citation_clicked: ['citation_ref', 'source_count'],
    conversation_exported: ['message_count'],
    follow_up_clicked: ['position', 'response_id', 'suggestion_count'],
    question_edited: ['message_count', 'message_index'],
    question_queued: [],
    share_link_sent: [],
    sources_opened: ['response_id', 'source_count'],
  }).map(([event, properties]) => [
    event,
    new Set([...COMMON_PROPERTIES, ...properties]),
  ]),
);
/* eslint-enable camelcase -- end of PostHog event names. */

const isSharedConversationUrl = (value: string): boolean =>
  new URL(value, location.origin).pathname.startsWith(
    SHARED_CONVERSATION_PATH_PREFIX,
  );

const maskPathname = (pathname: string): string =>
  pathname
    .split('/')
    .map((segment) =>
      segment.length === 0 ||
      (segment.length <= MAX_ROUTE_WORD_LENGTH &&
        ROUTE_WORD_PATTERN.test(segment))
        ? segment
        : ID_PLACEHOLDER,
    )
    .join('/');

// Origin and masked pathname only: no query, hash or identifiers.
const reduceUrl = (value: string): string | undefined => {
  try {
    const url = new URL(value, location.origin);

    return `${url.origin}${maskPathname(url.pathname)}`;
  } catch {
    return undefined;
  }
};

const key = process.env['NEXT_PUBLIC_POSTHOG_KEY'];
const appRevision = process.env['APP_REVISION'];
const configuredHost = process.env['NEXT_PUBLIC_POSTHOG_HOST']?.trim();
const apiHost =
  configuredHost === undefined || configuredHost.length === 0
    ? DEFAULT_POSTHOG_HOST
    : configuredHost;

if (
  key !== undefined &&
  key.length > 0 &&
  !location.pathname.startsWith(SHARED_CONVERSATION_PATH_PREFIX)
) {
  let distinctId: string | undefined;
  try {
    distinctId = getAnonUserId();
  } catch {
    // storage blocked
  }

  /* eslint-disable camelcase -- PostHog SDK option names are snake_case. */
  // Every feature is set explicitly, so project settings cannot turn on
  // anything beyond the events below and web vitals.
  posthog.init(key, {
    advanced_disable_feature_flags: true,
    advanced_disable_flags: true,
    api_host: apiHost,
    autocapture: false,
    before_send: (event) => {
      const allowed = EVENT_PROPERTIES.get(event.event);
      if (allowed === undefined) {
        return null;
      }
      const currentUrl: unknown = event.properties['$current_url'];
      const pathname: unknown = event.properties['$pathname'];
      if (
        location.pathname.startsWith(SHARED_CONVERSATION_PATH_PREFIX) ||
        (typeof currentUrl === 'string' &&
          isSharedConversationUrl(currentUrl)) ||
        (typeof pathname === 'string' &&
          pathname.startsWith(SHARED_CONVERSATION_PATH_PREFIX))
      ) {
        return null;
      }
      const kept: Record<string, unknown> = Object.fromEntries(
        Object.entries(event.properties).filter(
          ([name]) => allowed.has(name) && name !== '$current_url',
        ),
      );
      const reducedUrl =
        typeof currentUrl === 'string' && allowed.has('$current_url')
          ? reduceUrl(currentUrl)
          : undefined;
      const keptPathname = kept['$pathname'];
      const exception =
        event.event === '$exception'
          ? sanitizeException(event.properties, location.origin)
          : {};
      if (exception === null) {
        return null;
      }
      event.properties = {
        ...kept,
        ...(reducedUrl !== undefined && { $current_url: reducedUrl }),
        ...(typeof keptPathname === 'string' && {
          $pathname: maskPathname(keptPathname),
        }),
        ...(event.event === '$pageview' && {
          referrer_kind: pageviewReferrerKind(
            event.properties['navigation_type'],
          ),
        }),
        ...exception,
        // Stops PostHog from resolving the IP to a city, postal code and
        // coordinates.
        $geoip_disable: true,
      };
      return event;
    },
    bootstrap:
      distinctId === undefined ? undefined : { distinctID: distinctId },
    capture_dead_clicks: false,
    capture_exceptions: false,
    capture_heatmaps: false,
    capture_pageleave: false,
    // Counts visits (including ones that never ask a question); the history
    // listener covers client-side navigations of the app router.
    capture_pageview: 'history_change',
    // Web vitals feed the Core Web Vitals dashboard; network timing is replay only.
    capture_performance: {
      network_timing: false,
      web_vitals: true,
      web_vitals_attribution: false,
    },
    disable_capture_url_hashes: true,
    disable_conversations: true,
    disable_external_dependency_loading: true,
    disable_scroll_properties: true,
    disable_session_recording: true,
    disable_surveys: true,
    disable_web_experiments: true,
    logs: { captureConsoleLogs: false },
    // The distinct id is bootstrapped from the app's own anonymous id on every
    // load, so nothing needs PostHog's own storage.
    persistence: 'memory',
    person_profiles: 'never',
    rageclick: false,
    respect_dnt: true,
    save_campaign_params: false,
    save_referrer: false,
  });
  posthog.register({
    service: 'chat-bot-web',
    ...(appRevision !== undefined &&
      appRevision.length > 0 && { app_revision: appRevision }),
  });
  // before_send drops these on shared conversations, like every other event.
  observeErrors(globalThis, (properties) => {
    posthog.capture('$exception', properties);
  });
  /* eslint-enable camelcase -- end of PostHog snake_case options. */
}
