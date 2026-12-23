const OFFSET = /(?:z|[+-]\d{2}:?\d{2})$/iu;

// The API writes its times in UTC without saying so, which the browser would
// read as local time. NaN when the value is not a time.
export const serverTime = (value: string): number =>
  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  Date.parse(OFFSET.test(value) ? value : `${value}Z`);

/* eslint-disable unicorn/prefer-temporal -- browser support is required here. */
// "23.12.", with the year when it is not this one. Numeric on purpose: browsers
// often lack Macedonian month names.
export const shortDate = (value: string): null | string => {
  const date = new Date(serverTime(value));
  if (Number.isNaN(date.getTime())) return null;

  const sameYear = date.getFullYear() === new Date().getFullYear();
  const dayMonth = `${date.getDate()}.${date.getMonth() + 1}.`;
  return sameYear ? dayMonth : `${dayMonth}${date.getFullYear()}`;
};

// "23.12. 14:05"
export const shortDateTime = (value: string): null | string => {
  const day = shortDate(value);
  if (day === null) return null;

  const date = new Date(serverTime(value));
  const minutes = String(date.getMinutes()).padStart(2, '0');
  return `${day} ${date.getHours()}:${minutes}`;
};
/* eslint-enable unicorn/prefer-temporal -- end of browser date handling. */
