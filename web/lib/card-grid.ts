// One item fills the card; more sit in two columns, or in rows on a phone.
export const cardGrid = (count: number): string =>
  count > 1
    ? 'grid divide-y divide-border/60 sm:grid-cols-2 sm:divide-y-0'
    : 'grid';
