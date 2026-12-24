const SKOPJE_CLOCK = new Intl.DateTimeFormat('en-GB', {
  hour: '2-digit',
  hourCycle: 'h23',
  minute: '2-digit',
  timeZone: 'Europe/Skopje',
});

// "01:00", on Skopje's clock; null for a date that cannot be read.
export const formatClockTime = (value: string): null | string => {
  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? null : SKOPJE_CLOCK.format(date);
};
