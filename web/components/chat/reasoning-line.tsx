import { formatDuration } from '@/lib/duration';
import { useT } from '@/lib/use-language';

// Says that the model thinks or thought, and for how long. Its notes stay out:
// they are written in English and about how to answer.
export const ReasoningLine = ({
  durationMs,
  streaming = false,
}: {
  durationMs?: null | number;
  streaming?: boolean;
}) => {
  const t = useT();

  return (
    <p
      className="mb-2 text-xs text-muted-foreground"
      data-testid="reasoning"
    >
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
    </p>
  );
};
