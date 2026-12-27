import { Check, Copy } from 'lucide-react';
import { useEffect, useState } from 'react';

import { Button } from '@/components/ui/button';
import { useT } from '@/lib/use-language';

const COPY_FEEDBACK_MS = 2_000;

export const CopyButton = ({
  getText,
  label,
}: {
  getText: () => string;
  label: string;
}) => {
  const t = useT();

  type CopyState = 'copied' | 'failed' | 'idle';
  const [state, setState] = useState<CopyState>('idle');

  useEffect(() => {
    const timer = setTimeout(() => {
      setState('idle');
    }, COPY_FEEDBACK_MS);
    return () => {
      clearTimeout(timer);
    };
  }, [state]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(getText());
      setState('copied');
    } catch {
      setState('failed');
    }
  };

  const feedback = {
    copied: t('committee.copied'),
    failed: t('committee.copyFailed'),
    idle: null,
  }[state];

  // The button keeps its label as its name; a status inside a button is not
  // part of the name in Chrome, so the result is announced next to it.
  return (
    <>
      <Button
        aria-label={label}
        className="pointer-coarse:min-h-11"
        onClick={() => {
          void handleCopy();
        }}
        type="button"
        variant="outline"
      >
        {state === 'copied' ? (
          <Check
            aria-hidden="true"
            className="size-4"
          />
        ) : (
          <Copy
            aria-hidden="true"
            className="size-4"
          />
        )}
        <span aria-hidden="true">{feedback ?? label}</span>
      </Button>
      <output className="sr-only">{feedback}</output>
    </>
  );
};
