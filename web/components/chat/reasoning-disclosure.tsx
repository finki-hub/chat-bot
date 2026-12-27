import { ChevronRight } from 'lucide-react';
import { useId, useState } from 'react';

import { MessageResponse } from '@/components/ai-elements/message';
import { Reveal } from '@/components/ui/reveal';
import { formatDuration } from '@/lib/duration';
import { useT } from '@/lib/use-language';

export const ReasoningDisclosure = ({
  durationMs,
  streaming = false,
  text,
}: {
  durationMs?: null | number;
  streaming?: boolean;
  text: string;
}) => {
  const t = useT();

  // Closed by default, also while thinking: the shimmering label shows progress
  // and the reasoning is one click away.
  const [open, setOpen] = useState(false);
  const panelId = useId();

  if (text.length === 0) {
    return null;
  }

  return (
    <div
      className="mb-2"
      data-testid="reasoning"
    >
      <button
        aria-controls={panelId}
        aria-expanded={open}
        className="inline-flex items-center gap-1 rounded-md text-xs text-muted-foreground transition-colors hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        onClick={() => {
          setOpen(!open);
        }}
        type="button"
      >
        <ChevronRight
          aria-hidden="true"
          className={`size-3 transition-transform ${open ? 'rotate-90' : ''}`}
        />
        {streaming ? (
          <span className="text-shimmer">{t('thread.thinking')}</span>
        ) : (
          <span>
            {t('thread.reasoning')}
            {typeof durationMs === 'number' && durationMs > 0
              ? ` · ${formatDuration(t, durationMs)}`
              : null}
          </span>
        )}
      </button>
      {open ? (
        <Reveal>
          <div
            className="mt-1 border-l-2 border-border pl-3 text-sm text-muted-foreground"
            data-testid="reasoning-panel"
            id={panelId}
          >
            <MessageResponse>{text}</MessageResponse>
          </div>
        </Reveal>
      ) : null}
    </div>
  );
};
