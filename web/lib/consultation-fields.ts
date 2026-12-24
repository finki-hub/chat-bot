const MEETING_HOSTS = new Set([
  'meet.google.com',
  'teams.live.com',
  'teams.microsoft.com',
  'zoom.us',
]);
const MEETING_HOST_SUFFIXES = ['.finki.ukim.mk', '.zoom.us'];
const MAX_LINK_LENGTH = 1_000;
const OFFSET_TIME_RE =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})$/u;

// An online consultation's link, only on FINKI or a known meeting service.
export const meetingUrl = (value: unknown): string | undefined => {
  if (typeof value !== 'string' || value.length > MAX_LINK_LENGTH) {
    return undefined;
  }

  try {
    const url = new URL(value);

    if (url.protocol !== 'https:') {
      return undefined;
    }

    const host = url.hostname.toLowerCase();

    return MEETING_HOSTS.has(host) ||
      MEETING_HOST_SUFFIXES.some((suffix) => host.endsWith(suffix))
      ? url.href
      : undefined;
  } catch {
    return undefined;
  }
};

/* eslint-disable unicorn/prefer-temporal -- browser support is required here. */
// An ISO time with its offset, as the API writes when stale slots were read.
export const offsetTime = (value: unknown): string | undefined =>
  typeof value === 'string' &&
  OFFSET_TIME_RE.test(value) &&
  !Number.isNaN(Date.parse(value))
    ? value
    : undefined;

// Chrome has no Macedonian dates and would write "12/12, 09:40 PM".
const READ_AT = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric',
  hour: '2-digit',
  minute: '2-digit',
  month: 'numeric',
  timeZone: 'Europe/Skopje',
});

const DAY_AND_MONTH = /^(?<day>\d+)\/(?<month>\d+)/u;

// When stale slots were read, as "12.12., 21:40" in Skopje time.
export const readAt = (value: string): string =>
  READ_AT.format(new Date(value)).replace(DAY_AND_MONTH, '$<day>.$<month>.');
/* eslint-enable unicorn/prefer-temporal -- end of the date helpers. */
