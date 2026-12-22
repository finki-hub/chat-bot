const OFFSET = /(?:z|[+-]\d{2}:?\d{2})$/iu;

// The API writes its times in UTC without saying so, which the browser would
// read as local time. NaN when the value is not a time.
export const serverTime = (value: string): number =>
  // eslint-disable-next-line unicorn/prefer-temporal -- browser support is required here.
  Date.parse(OFFSET.test(value) ? value : `${value}Z`);
