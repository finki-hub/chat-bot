import type { ReactNode } from 'react';

// A yearly number after its bar. The number carries the value, so the bar is
// hidden from screen readers and adds no text to an exported table.
export const YearBar = ({
  children,
  'data-share': share,
}: {
  children?: ReactNode;
  'data-share'?: string;
}) => {
  const width = Math.min(Math.max(Number(share) || 0, 0), 100);

  return (
    <span className="flex items-center gap-3">
      <span
        aria-hidden="true"
        className="block w-24 shrink-0 sm:w-56"
      >
        <span
          className={`block h-2 rounded-r-[4px] bg-primary ${width > 0 ? 'min-w-0.5' : ''}`}
          data-testid="year-bar"
          style={{ width: `${width}%` }}
        />
      </span>
      {/* The number was already readable before the bar joined it. */}
      <span className="flex-1 whitespace-nowrap tabular-nums [&_fade-word]:animate-none!">
        {children}
      </span>
    </span>
  );
};
