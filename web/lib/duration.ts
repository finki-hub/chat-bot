export const formatDuration = (ms: number): string =>
  ms >= 1_000
    ? `${(ms / 1_000).toFixed(1).replace('.', ',')}\u{A0}с`
    : `${Math.round(ms)}\u{A0}мс`;
