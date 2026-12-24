import type { ReactNode } from 'react';

// Content that a button opens: it slides down instead of jumping in. Closed
// content that stays in the page is hidden on phones only.
export const Reveal = ({
  children,
  open = true,
}: {
  children: ReactNode;
  open?: boolean;
}) => (
  <div className={open ? 'reveal' : 'max-sm:hidden'}>
    <div>{children}</div>
  </div>
);
