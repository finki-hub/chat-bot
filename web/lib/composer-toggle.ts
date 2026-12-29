import { cn } from '@/lib/utils';

// On is a tint, so the send button stays the strongest colour in the box.
export const composerToggleClass = (on: boolean, labelled: boolean): string =>
  cn(
    'min-h-11 min-w-11 w-fit shrink-0 gap-1.5 rounded-full px-0 text-xs font-medium sm:px-3 sm:pointer-fine:min-h-8',
    labelled && 'px-2.5',
    on &&
      'bg-primary/15 text-primary hover:bg-primary/25 hover:text-primary dark:hover:bg-primary/25',
  );
